"""Statistical portfolio baselines."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from .config import PortfolioConfig
from .portfolio import equal_weight, solve_mvo


def _corr_distance(Sigma: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.clip(np.diag(Sigma), 1e-12, None))
    corr = Sigma / np.outer(sd, sd)
    corr = np.clip(corr, -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(dist, 0.0)
    return dist


def _cluster_var(
    idxs: list[int], Sigma: np.ndarray, mode: str
) -> tuple[float, np.ndarray]:
    sub = Sigma[np.ix_(idxs, idxs)]
    inv_var = 1.0 / np.clip(np.diag(sub), 1e-12, None)
    p = inv_var / inv_var.sum()
    if mode == "hrp":
        var = float(p @ sub @ p)
    else:  # HERC: inverse-volatility (naive risk parity) within cluster
        inv_vol = 1.0 / np.sqrt(np.clip(np.diag(sub), 1e-12, None))
        p = inv_vol / inv_vol.sum()
        var = float(p @ sub @ p)
    return var, p


def _recursive_bisect(
    order: list[int], Sigma: np.ndarray, mode: str, alpha: float, out: np.ndarray
) -> None:
    if len(order) == 1:
        out[order[0]] = alpha
        return
    mid = len(order) // 2
    left, right = order[:mid], order[mid:]
    var_l, p_l = _cluster_var(left, Sigma, mode)
    var_r, p_r = _cluster_var(right, Sigma, mode)
    if mode == "hrp":
        # inverse-variance allocation (Lopez de Prado)
        inv_l, inv_r = 1.0 / max(var_l, 1e-12), 1.0 / max(var_r, 1e-12)
        a_l = inv_l / (inv_l + inv_r)
    else:
        # equalize cluster risk contributions (Raffinot-style HERC split)
        a_l = np.sqrt(var_r) / (np.sqrt(var_l) + np.sqrt(var_r) + 1e-18)
    _recursive_bisect(left, Sigma, mode, alpha * a_l, out)
    _recursive_bisect(right, Sigma, mode, alpha * (1.0 - a_l), out)


def hrp_weights(Sigma: np.ndarray, mode: str = "hrp") -> np.ndarray:
    """Hierarchical risk parity / hierarchical equal risk contribution weights."""
    n = Sigma.shape[0]
    dist = _corr_distance(Sigma)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    order = leaves_list(Z).astype(int).tolist()
    out = np.zeros(n)
    _recursive_bisect(order, Sigma, mode, 1.0, out)
    out = np.clip(out, 0.0, None)
    s = out.sum()
    return out / s if s > 0 else equal_weight(n)


def black_litterman_returns(
    mu_view: np.ndarray,
    Sigma: np.ndarray,
    gamma: float | None = None,
    w_mkt: np.ndarray | None = None,
    tau: float = 0.25,
) -> np.ndarray:
    """Black-Litterman posterior with full-set views P=I and diagonal Omega.

    Pi = gamma * Sigma @ w_mkt is the implied equilibrium excess return.
    Omega = tau * diag(Sigma) expresses view uncertainty relative to equilibrium.
    gamma is expected in the same units as Sigma (percent units here).
    """
    if gamma is None:
        gamma = 0.05
    n = len(mu_view)
    if w_mkt is None:
        w_mkt = equal_weight(n)
    pi = gamma * Sigma @ w_mkt
    omega = tau * np.diag(np.diag(Sigma))
    posterior = pi + Sigma @ np.linalg.solve(Sigma + omega, mu_view - pi)
    return posterior


def sample_cov_monthly_pct(hist: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf covariance from monthly percent returns (T x N)."""
    lw = LedoitWolf().fit(hist)
    cov = np.asarray(lw.covariance_, dtype=float)
    return 0.5 * (cov + cov.T)


def michaud_target_weights(
    hist: np.ndarray,
    cfg: PortfolioConfig,
    n_resamples: int = 30,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Michaud (1998) resampled efficient frontier: average of resampled MVO weights."""
    rng = rng or np.random.default_rng(0)
    T, N = hist.shape
    w_acc = np.zeros(N)
    for _ in range(n_resamples):
        idx = rng.integers(0, T, size=T)
        boot = hist[idx]
        cov = sample_cov_monthly_pct(boot)
        mu = boot.mean(axis=0)
        mu = mu - mu.mean()
        w = solve_mvo(
            mu=mu,
            Sigma=cov,
            w_prev=equal_weight(N),
            cfg=cfg,
            gamma=cfg.gamma,
            include_cost=False,
            turnover_cap=2.0,
        )
        w_acc += w
    w_acc /= n_resamples
    return w_acc
