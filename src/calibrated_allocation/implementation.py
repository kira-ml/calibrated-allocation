"""Financial implementation layer: sector limits, liquidity, and market impact.

This module applies realistic implementation constraints and a convex
quadratic temporary market-impact proxy (not the full Almgren-Chriss
optimal-execution model) to existing target portfolios. It does not retrain
forecasts; it answers what happens when learned portfolios meet
sector-concentration limits and liquidity/capacity limits.

All returns, volatilities, and costs are in monthly percent units. Weights are
fractions of NAV. ADV is dollars per trading day.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import cvxpy as cp

from . import config as C
from .config import PortfolioConfig
from .portfolio import _feasible, _solve


def load_sector_map(path: Path | None = None) -> dict[str, str]:
    """Load and validate the static ticker -> sector CSV used by v0.4."""
    path = Path(path) if path is not None else C.ROOT / "data" / "sector_map.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing sector map: {path}")
    df = pd.read_csv(path)
    if not {"ticker", "sector"}.issubset(df.columns):
        raise ValueError("sector_map.csv must contain ticker and sector columns")
    if df["ticker"].duplicated().any():
        raise ValueError("sector_map.csv contains duplicate tickers")
    if df[["ticker", "sector"]].isna().any().any():
        raise ValueError("sector_map.csv contains missing values")
    mapping = {str(r.ticker): str(r.sector) for r in df.itertuples(index=False)}
    if not mapping:
        raise ValueError("sector_map.csv is empty")
    return mapping


def sector_matrix(
    universe: list[str], sector_map: dict[str, str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Return a one-hot sector exposure matrix G (N x K) and sorted sector names.

    `sector_map` defaults to `config.SECTOR_BY_TICKER`; v0.4 passes the mapping
    loaded from `data/sector_map.csv` after asserting it agrees with the config.
    """
    mapping = C.SECTOR_BY_TICKER if sector_map is None else sector_map
    missing = [t for t in universe if t not in mapping]
    if missing:
        raise KeyError(f"sector map missing tickers: {missing}")
    names = sorted({mapping[t] for t in universe})
    idx = {name: k for k, name in enumerate(names)}
    G = np.zeros((len(universe), len(names)), dtype=float)
    for i, ticker in enumerate(universe):
        G[i, idx[mapping[ticker]]] = 1.0
    return G, names


def impact_coefficients(
    sigma_pct: np.ndarray,
    adv_usd: np.ndarray,
    aum_usd: float,
    eta: float = 0.1,
) -> np.ndarray:
    """Quadratic temporary-impact coefficients in percent per weight-squared.

    For a traded weight change dw_i = w_i - w_prev_i, participation is
    (AUM / ADV_i) * |dw_i|. This module uses a convex quadratic temporary-impact
    proxy in monthly percent units:

        cost_i = 0.5 * eta * sigma_pct_i * (AUM / ADV_i) * dw_i^2

    where sigma_pct_i is monthly volatility in percent. The 0.5 is a modeling
    normalization (average linear temporary impact over the trade), not a
    calibrated execution parameter; eta is uncalibrated and the analysis reports
    an eta sensitivity grid. This is not the full Almgren-Chriss optimal-execution
    convention (which includes permanent impact and execution trajectory). The
    sign of dw_i is irrelevant because the cost is symmetric.
    """
    sigma = np.asarray(sigma_pct, dtype=float)
    adv = np.asarray(adv_usd, dtype=float)
    if sigma.shape != adv.shape:
        raise ValueError("sigma_pct and adv_usd must have the same shape")
    if not (np.isfinite(sigma).all() and (sigma >= 0).all()):
        raise ValueError("sigma_pct must be finite and nonnegative")
    if not (np.isfinite(adv).all() and (adv > 0).all()):
        raise ValueError("adv_usd must be finite and strictly positive")
    if not np.isfinite(aum_usd) or aum_usd < 0:
        raise ValueError("aum_usd must be finite and nonnegative")
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("eta must be finite and nonnegative")
    return 0.5 * float(eta) * sigma * (float(aum_usd) / adv)


def quadratic_impact_cost_series(
    weights: np.ndarray,
    prev_weights: np.ndarray,
    sigma_pct: np.ndarray,
    adv_usd: np.ndarray,
    aum_usd: float,
    eta: float = 0.1,
) -> np.ndarray:
    """Monthly temporary-impact cost in percent for a weight path (T x N)."""
    w = np.asarray(weights, dtype=float)
    wp = np.asarray(prev_weights, dtype=float)
    sig = np.asarray(sigma_pct, dtype=float)
    adv = np.asarray(adv_usd, dtype=float)
    if (
        w.ndim != 2
        or w.shape != wp.shape
        or w.shape != sig.shape
        or w.shape != adv.shape
    ):
        raise ValueError("weight/sigma/adv arrays must share shape (T, N)")
    coef = impact_coefficients(sig, adv, aum_usd, eta)
    return np.sum(coef * (w - wp) ** 2, axis=1)


def phase_in_sector_bounds(
    prev_weights: np.ndarray,
    G: np.ndarray,
    sector_cap: float,
    max_aggregate_reduction: float = 0.14,
) -> tuple[np.ndarray, float]:
    """Time-varying hard sector bounds that preserve the turnover budget.

    If the pre-trade portfolio breaches the sector cap, the aggregate over-cap
    exposure is reduced by at most `max_aggregate_reduction` in that rebalance
    (allocated proportionally to each breaching sector's excess). Reducing an
    aggregate exposure by d requires at least 2*d of L1 weight turnover (sell d,
    buy d elsewhere), so ``2 * max_aggregate_reduction <= turnover_cap``.

    Returns (bounds, required_reduction_l1_lower_bound).
    """
    w = np.asarray(prev_weights, dtype=float)
    G = np.asarray(G, dtype=float)
    if w.ndim != 1 or G.ndim != 2 or G.shape[0] != len(w):
        raise ValueError("G rows must match the weight vector")
    if not np.isfinite(sector_cap) or not (0.0 < sector_cap < 1.0):
        raise ValueError("sector_cap must be in (0, 1)")
    if not np.isfinite(max_aggregate_reduction) or max_aggregate_reduction <= 0:
        raise ValueError("max_aggregate_reduction must be positive")
    exposure = w @ G
    excess = np.maximum(exposure - float(sector_cap), 0.0)
    total_excess = float(excess.sum())
    if total_excess <= 1e-12:
        bounds = np.full(G.shape[1], float(sector_cap), dtype=float)
        return bounds, 0.0
    scale = min(1.0, float(max_aggregate_reduction) / total_excess)
    reduction = excess * scale
    bounds = np.maximum(float(sector_cap), exposure - reduction)
    required_l1 = 2.0 * float(reduction.sum())
    if float(bounds.sum()) < 1.0 - 1e-9:
        raise ValueError("phased sector bounds cannot sum to one; infeasible cap")
    return bounds, required_l1


def min_sector_compliance_turnover(
    weights: np.ndarray, G: np.ndarray, sector_cap: float
) -> np.ndarray:
    """Lower bound on L1 turnover required to satisfy sector caps each month.

    For each row, minimum aggregate selling needed is sum_k max(0, e_k - cap),
    and buying the same amount elsewhere doubles L1 turnover. Box constraints can
    only increase the requirement, so this is a lower bound on compliance cost.
    """
    w = np.asarray(weights, dtype=float)
    G = np.asarray(G, dtype=float)
    if w.ndim != 2 or G.shape[0] != w.shape[1]:
        raise ValueError("weights must be (T, N) and G rows N")
    exposure = w @ G
    excess = np.maximum(exposure - float(sector_cap), 0.0).sum(axis=1)
    return 2.0 * excess


def solve_constrained_overlay(
    target: np.ndarray,
    w_prev: np.ndarray,
    cfg: PortfolioConfig,
    G: np.ndarray,
    sector_bounds: np.ndarray,
    impact_coeff: np.ndarray,
    tracking_scale: float = 10.0,
) -> np.ndarray:
    """Project a target onto sector/turnover limits while pricing impact and cost.

    minimize 0.5*tracking_scale*||w-target||^2 + cost_pct*||w-w_prev||_1
             + sum_i impact_coeff_i*(w_i-w_prev_i)^2
    subject to sum(w)=1, box constraints, L1 turnover cap, and
               G' w <= sector_bounds.
    """
    target = np.asarray(target, dtype=float)
    w_prev = np.asarray(w_prev, dtype=float)
    impact_coeff = np.asarray(impact_coeff, dtype=float)
    G = np.asarray(G, dtype=float)
    sector_bounds = np.asarray(sector_bounds, dtype=float)
    n = len(target)
    if w_prev.shape != (n,) or impact_coeff.shape != (n,):
        raise ValueError("target, w_prev, and impact_coeff must share shape (N,)")
    if G.shape[0] != n or sector_bounds.shape != (G.shape[1],):
        raise ValueError("sector matrix and bounds are incompatible with target")
    if not (np.isfinite(target).all() and np.isfinite(w_prev).all()):
        raise ValueError("target and w_prev must be finite")
    if not np.isfinite(sector_bounds).all() or np.any(sector_bounds <= 0):
        raise ValueError("sector_bounds must be finite and positive")
    if not np.isfinite(tracking_scale) or tracking_scale <= 0:
        raise ValueError("tracking_scale must be positive")

    w = cp.Variable(n)
    buy = cp.Variable(n, nonneg=True)
    sell = cp.Variable(n, nonneg=True)
    constraints = [
        cp.sum(w) == 1.0,
        w >= cfg.min_weight,
        w <= cfg.max_weight,
        w - w_prev == buy - sell,
        cp.sum(buy) + cp.sum(sell) <= cfg.turnover_cap,
        G.T @ w <= sector_bounds + 1e-10,
    ]
    objective = (
        0.5 * float(tracking_scale) * cp.sum_squares(w - target)
        + cfg.cost_pct * (cp.sum(buy) + cp.sum(sell))
        + cp.sum(cp.multiply(impact_coeff, cp.square(w - w_prev)))
    )
    prob = cp.Problem(cp.Minimize(objective), constraints)
    _solve(prob, qp=True)
    value = np.asarray(w.value, dtype=float)

    def _ok(v: np.ndarray) -> bool:
        return _feasible(v, cfg, w_prev, cfg.turnover_cap) and bool(
            np.all(G.T @ v <= sector_bounds + 5e-4)
        )

    if not _ok(value):
        prob.solve(solver=cp.SCS, eps=1e-8, max_iters=80000, verbose=False)
        value = np.asarray(w.value, dtype=float)
        if not _ok(value):
            raise RuntimeError(
                "constrained overlay failed feasibility validation "
                f"(status={prob.status}, sum={float(value.sum()):.6f}, "
                f"turnover={float(np.abs(value - w_prev).sum()):.6f}, "
                f"max_sector={float((G.T @ value).max()):.6f})"
            )
    return value


def sector_exposure_diagnostics(weights: np.ndarray, G: np.ndarray) -> dict:
    """Sector concentration diagnostics for a weight path (T x N)."""
    w = np.asarray(weights, dtype=float)
    G = np.asarray(G, dtype=float)
    if w.ndim != 2 or G.shape[0] != w.shape[1]:
        raise ValueError("weights must be (T, N) and G rows N")
    exposures = w @ G
    max_sector = exposures.max(axis=1)
    return {
        "avg_max_sector": float(max_sector.mean()),
        "median_max_sector": float(np.median(max_sector)),
        "max_sector": float(max_sector.max()),
        "sector_exposure_mean": exposures.mean(axis=0).tolist(),
    }
