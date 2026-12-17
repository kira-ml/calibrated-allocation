"""Convex portfolio solvers and the differentiable optimization layer.

All objectives are in percent units: expected returns and transaction costs are
monthly percentage points, covariance is monthly percent-squared.
"""

from __future__ import annotations

from functools import lru_cache

import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer

from .config import PortfolioConfig


def _solve(prob: cp.Problem, qp: bool = False) -> None:
    """Solve with a deterministic solver hierarchy and a final feasibility fallback."""
    attempts: list[tuple[str, dict]] = [
        (
            cp.CLARABEL,
            {
                "max_iter": 500,
                "tol_gap_abs": 1e-9,
                "tol_gap_rel": 1e-9,
                "tol_feas": 1e-9,
            },
        ),
    ]
    if qp:
        attempts.append(
            (
                cp.OSQP,
                {
                    "eps_abs": 1e-8,
                    "eps_rel": 1e-8,
                    "max_iter": 10000,
                    "polishing": True,
                },
            )
        )
    attempts.append((cp.SCS, {"eps": 1e-7, "max_iters": 50000}))
    last_status = None
    for solver, options in attempts:
        try:
            prob.solve(solver=solver, verbose=False, **options)
            last_status = prob.status
            if prob.status in ("optimal", "optimal_inaccurate"):
                return
        except cp.error.SolverError:
            continue
    raise RuntimeError(
        f"CVXPY solve failed across solver hierarchy (last status {last_status})"
    )


def _feasible(
    w: np.ndarray,
    cfg: PortfolioConfig,
    w_prev: np.ndarray,
    cap: float,
    tol: float = 2e-4,
) -> bool:
    if w is None or w.shape != w_prev.shape or not np.isfinite(w).all():
        return False
    return bool(
        abs(float(w.sum()) - 1.0) <= tol
        and float(w.min()) >= cfg.min_weight - tol
        and float(w.max()) <= cfg.max_weight + tol
        and float(np.abs(w - w_prev).sum()) <= cap + tol
    )


def _solve_and_get(
    prob: cp.Problem,
    w: cp.Variable,
    cfg: PortfolioConfig,
    w_prev: np.ndarray,
    cap: float,
    qp: bool,
) -> np.ndarray:
    _solve(prob, qp=qp)
    value = np.asarray(w.value, dtype=float)
    if _feasible(value, cfg, w_prev, cap):
        return value
    # One final higher-accuracy cone fallback.
    prob.solve(solver=cp.SCS, eps=1e-8, max_iters=80000, verbose=False)
    value = np.asarray(w.value, dtype=float)
    if not _feasible(value, cfg, w_prev, cap):
        raise RuntimeError("portfolio solution failed feasibility validation")
    return value


def solve_mvo(
    mu: np.ndarray,
    Sigma: np.ndarray,
    w_prev: np.ndarray,
    cfg: PortfolioConfig,
    robust_radius: float = 0.0,
    L: np.ndarray | None = None,
    gamma: float | None = None,
    include_cost: bool = True,
    turnover_cap: float | None = None,
) -> np.ndarray:
    """Solve the long-only, cost-aware, box-constrained MVO problem.

    maximize mu'w - gamma/2 w'Sigma w - kappa ||w-w_prev||_1 - r ||L'w||_2
    """
    n = len(mu)
    if robust_radius < 0:
        raise ValueError("robust_radius must be nonnegative")
    if robust_radius > 0 and L is None:
        raise ValueError("L is required when robust_radius > 0")
    gamma = cfg.gamma if gamma is None else gamma
    cap = cfg.turnover_cap if turnover_cap is None else turnover_cap
    w = cp.Variable(n)
    b = cp.Variable(n, nonneg=True)
    s = cp.Variable(n, nonneg=True)
    constraints = [
        cp.sum(w) == 1.0,
        w >= cfg.min_weight,
        w <= cfg.max_weight,
        w - w_prev == b - s,
        cp.sum(b) + cp.sum(s) <= cap,
    ]
    objective = -cp.sum(cp.multiply(mu, w)) + 0.5 * gamma * cp.quad_form(
        w, cp.psd_wrap(Sigma)
    )
    if include_cost:
        objective += cfg.cost_pct * (cp.sum(b) + cp.sum(s))
    if robust_radius > 0 and L is not None:
        t = cp.Variable()
        constraints.append(cp.SOC(t, L.T @ w))
        objective += robust_radius * t
    prob = cp.Problem(cp.Minimize(objective), constraints)
    return _solve_and_get(prob, w, cfg, w_prev, cap, qp=(robust_radius == 0.0))


def solve_min_variance(
    Sigma: np.ndarray,
    w_prev: np.ndarray,
    cfg: PortfolioConfig,
    include_cost: bool = True,
    gamma: float | None = None,
) -> np.ndarray:
    return solve_mvo(
        mu=np.zeros(Sigma.shape[0]),
        Sigma=Sigma,
        w_prev=w_prev,
        cfg=cfg,
        gamma=cfg.gamma if gamma is None else gamma,
        include_cost=include_cost,
    )


def solve_tracking(
    target: np.ndarray,
    w_prev: np.ndarray,
    cfg: PortfolioConfig,
    tracking_scale: float = 100.0,
) -> np.ndarray:
    """Project a target portfolio onto constraints with the common turnover cap."""
    n = len(target)
    w = cp.Variable(n)
    b = cp.Variable(n, nonneg=True)
    s = cp.Variable(n, nonneg=True)
    constraints = [
        cp.sum(w) == 1.0,
        w >= cfg.min_weight,
        w <= cfg.max_weight,
        w - w_prev == b - s,
        cp.sum(b) + cp.sum(s) <= cfg.turnover_cap,
    ]
    objective = 0.5 * tracking_scale * cp.sum_squares(w - target)
    prob = cp.Problem(cp.Minimize(objective), constraints)
    return _solve_and_get(prob, w, cfg, w_prev, cfg.turnover_cap, qp=True)


@lru_cache(maxsize=4)
def _build_layer(
    n: int,
    gamma: float,
    cost_pct: float,
    max_weight: float,
    min_weight: float,
    cap: float,
    robust: bool,
    k: int,
):
    w = cp.Variable(n)
    b = cp.Variable(n, nonneg=True)
    s = cp.Variable(n, nonneg=True)
    mu = cp.Parameter(n)
    R = cp.Parameter((n, n))  # full risk factor, risk = 0.5*gamma*||R'w||^2
    w_prev = cp.Parameter(n)
    objective = (
        -cp.sum(cp.multiply(mu, w))
        + 0.5 * gamma * cp.sum_squares(R.T @ w)
        + cost_pct * (cp.sum(b) + cp.sum(s))
    )
    constraints = [
        w - w_prev == b - s,
        cp.sum(w) == 1.0,
        w >= min_weight,
        w <= max_weight,
        cp.sum(b) + cp.sum(s) <= cap,
        b >= 0.0,
        s >= 0.0,
    ]
    if robust:
        t = cp.Variable()
        B = cp.Parameter((k, n))  # compact factor: ||B w||_2 = ||L'w||_2
        radius = cp.Parameter(nonneg=True)
        constraints.append(cp.SOC(t, B @ w))
        objective = objective + radius * t
        params = [mu, R, B, w_prev, radius]
        variables = [w, b, s, t]
    else:
        params = [mu, R, w_prev]
        variables = [w, b, s]
    problem = cp.Problem(cp.Minimize(objective), constraints)
    if not problem.is_dpp():
        raise RuntimeError("Differentiable portfolio problem is not DPP")
    return CvxpyLayer(problem, parameters=params, variables=variables)


def portfolio_layer(
    cfg: PortfolioConfig, n: int, robust: bool = True, k: int | None = None
) -> CvxpyLayer:
    if k is None:
        k = n
    return _build_layer(
        n,
        float(cfg.gamma),
        float(cfg.cost_pct),
        float(cfg.max_weight),
        float(cfg.min_weight),
        float(cfg.turnover_cap),
        bool(robust),
        int(k),
    )


def forward_layer(
    layer: CvxpyLayer,
    mu: torch.Tensor,
    R: torch.Tensor,
    B: torch.Tensor,
    w_prev: torch.Tensor,
    radius: torch.Tensor,
) -> torch.Tensor:
    out = layer(mu, R, B, w_prev, radius)
    return out[0]


def forward_qp_layer(
    layer: CvxpyLayer,
    mu: torch.Tensor,
    R: torch.Tensor,
    w_prev: torch.Tensor,
) -> torch.Tensor:
    out = layer(mu, R, w_prev)
    return out[0]


def drift_weights(w: np.ndarray, ret_pct: np.ndarray) -> np.ndarray:
    """Pre-trade weights after holding target weights w through return ret_pct (percent)."""
    growth = 1.0 + np.asarray(ret_pct, dtype=float) / 100.0
    denom = float(np.asarray(w) @ growth)
    if not np.isfinite(denom) or denom <= 1e-12:
        return np.asarray(w, dtype=float).copy()
    return np.asarray(w, dtype=float) * growth / denom


def turnover_l1(w: np.ndarray, w_prev: np.ndarray) -> float:
    return float(np.abs(w - w_prev).sum())


def one_way_turnover(w: np.ndarray, w_prev: np.ndarray) -> float:
    return 0.5 * turnover_l1(w, w_prev)


def portfolio_vol(w: np.ndarray, Sigma: np.ndarray) -> float:
    return float(np.sqrt(max(0.0, w @ Sigma @ w)))


def equal_weight(n: int) -> np.ndarray:
    return np.ones(n, dtype=float) / n
