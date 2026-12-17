"""Performance, risk, and inference metrics."""

from __future__ import annotations

import numpy as np


def max_drawdown_pct(net_returns_pct: np.ndarray) -> float:
    nav = np.cumprod(1.0 + np.asarray(net_returns_pct) / 100.0)
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    dd = nav / peak - 1.0
    return float(dd.min() * 100.0) if len(dd) else 0.0


def drawdown_series_pct(net_returns_pct: np.ndarray) -> np.ndarray:
    nav = np.cumprod(1.0 + np.asarray(net_returns_pct) / 100.0)
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    return (nav / peak - 1.0) * 100.0


def performance_stats(
    net_returns_pct: np.ndarray,
    rf_pct: np.ndarray,
    one_way_turnover: np.ndarray | None = None,
) -> dict:
    r = np.asarray(net_returns_pct, dtype=float)
    rf = np.asarray(rf_pct, dtype=float)
    ex = r - rf
    T = len(r)
    ann_factor = 12.0
    mean_ann = float(r.mean() * ann_factor)
    geo_ann = float((np.prod(1.0 + r / 100.0) ** (ann_factor / T) - 1.0) * 100.0)
    vol_ann = float(r.std(ddof=1) * np.sqrt(ann_factor)) if T > 1 else float("nan")
    ex_vol = float(ex.std(ddof=1) * np.sqrt(ann_factor)) if T > 1 else float("nan")
    sharpe = (
        float(ex.mean() * ann_factor / ex_vol)
        if ex_vol and ex_vol > 1e-12
        else float("nan")
    )
    downside = float(np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) * np.sqrt(ann_factor))
    sortino = (
        float(ex.mean() * ann_factor / downside) if downside > 1e-12 else float("nan")
    )
    mdd = max_drawdown_pct(r)
    q05 = float(np.quantile(r, 0.05))
    cvar05 = float(r[r <= q05].mean()) if (r <= q05).any() else q05
    stats = {
        "n_months": int(T),
        "ann_mean_return_pct": mean_ann,
        "ann_geometric_return_pct": geo_ann,
        "ann_vol_pct": vol_ann,
        "ann_excess_vol_pct": ex_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown_pct": mdd,
        "calmar": float(geo_ann / abs(mdd)) if abs(mdd) > 1e-12 else float("nan"),
        "worst_month_pct": float(r.min()),
        "best_month_pct": float(r.max()),
        "cvar_5pct_month": cvar05,
        "skew": float(np.mean(((r - r.mean()) / (r.std(ddof=1) + 1e-12)) ** 3)),
        "excess_kurtosis": float(
            np.mean(((r - r.mean()) / (r.std(ddof=1) + 1e-12)) ** 4) - 3.0
        ),
        "hit_rate_vs_rf": float((ex > 0).mean()),
    }
    if one_way_turnover is not None:
        to = np.asarray(one_way_turnover, dtype=float)
        stats["avg_one_way_turnover"] = float(to.mean())
        stats["ann_one_way_turnover"] = float(to.mean() * 12.0)
    return stats


def block_bootstrap_indices(T: int, block: int, rng: np.random.Generator) -> np.ndarray:
    idx: list[int] = []
    while len(idx) < T:
        start = int(rng.integers(0, T))
        idx.extend(((start + np.arange(block)) % T).tolist())
    return np.asarray(idx[:T])


def sharpe_of(excess: np.ndarray) -> float:
    sd = excess.std(ddof=1)
    return (
        float(excess.mean() * 12.0 / (sd * np.sqrt(12.0)))
        if sd > 1e-12
        else float("nan")
    )


def bootstrap_difference(
    a_pct: np.ndarray,
    b_pct: np.ndarray,
    rf_pct: np.ndarray,
    n_boot: int = 2000,
    block: int = 6,
    seed: int = 123,
) -> dict:
    """Paired moving-block bootstrap for Sharpe(a)-Sharpe(b) and mean-return difference."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a_pct) - np.asarray(rf_pct)
    b = np.asarray(b_pct) - np.asarray(rf_pct)
    T = len(a)
    d_sharpe = np.empty(n_boot)
    d_mean = np.empty(n_boot)
    for i in range(n_boot):
        idx = block_bootstrap_indices(T, block, rng)
        d_sharpe[i] = sharpe_of(a[idx]) - sharpe_of(b[idx])
        d_mean[i] = (a[idx].mean() - b[idx].mean()) * 12.0
    return {
        "delta_sharpe": float(sharpe_of(a) - sharpe_of(b)),
        "delta_sharpe_ci95": [
            float(np.quantile(d_sharpe, 0.025)),
            float(np.quantile(d_sharpe, 0.975)),
        ],
        "delta_sharpe_prob_gt0": float((d_sharpe > 0).mean()),
        "delta_ann_excess_return_pct": float((a.mean() - b.mean()) * 12.0),
        "delta_ann_excess_return_ci95": [
            float(np.quantile(d_mean, 0.025)),
            float(np.quantile(d_mean, 0.975)),
        ],
        "delta_ann_excess_prob_gt0": float((d_mean > 0).mean()),
        "n_boot": n_boot,
        "block": block,
    }


def one_sided_t_stat(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / np.sqrt(len(x)))) if sd > 1e-12 else float("nan")
