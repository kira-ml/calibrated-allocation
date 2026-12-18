"""Statistical diagnostics for the flagship v2 profile."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .metrics import performance_stats


def bootstrap_pvalue(prob_gt0: float) -> float:
    """Two-sided bootstrap p-value from the paired probability of a positive difference."""
    p = float(prob_gt0)
    if not np.isfinite(p):
        return float("nan")
    p = min(max(p, 0.0), 1.0)
    return float(min(1.0, 2.0 * min(p, 1.0 - p)))


def holm_adjust(p_values: dict[str, float]) -> dict[str, dict[str, float]]:
    """Holm step-down adjusted p-values, preserving contrast names."""
    names = list(p_values)
    m = len(names)
    ordered = sorted(names, key=lambda n: p_values[n])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(ordered):
        raw = float(p_values[name])
        val = min(1.0, max(running, (m - rank) * raw))
        running = val
        adjusted[name] = val
    return {
        name: {"p_raw": float(p_values[name]), "p_holm": float(adjusted[name])}
        for name in names
    }


def cost_sensitivity(
    gross_returns_pct: np.ndarray,
    turnover_l1: np.ndarray,
    rf_pct: np.ndarray,
    cost_bps: Iterable[float] = (0.0, 5.0, 10.0, 20.0, 50.0),
) -> dict[str, dict[str, float]]:
    """Recompute net performance at alternative linear cost rates from fixed weights.

    gross_returns_pct and turnover_l1 are in percent / L1 weight units respectively.
    A cost of c basis points per unit traded subtracts (c / 100) * turnover_l1 percent.
    """
    gross = np.asarray(gross_returns_pct, dtype=float)
    turn = np.asarray(turnover_l1, dtype=float)
    rf = np.asarray(rf_pct, dtype=float)
    if gross.shape != turn.shape or gross.shape != rf.shape:
        raise ValueError(
            "gross_returns_pct, turnover_l1, and rf_pct must share a shape"
        )
    out: dict[str, dict[str, float]] = {}
    for bps in cost_bps:
        net = gross - (float(bps) / 100.0) * turn
        st = performance_stats(net, rf, 0.5 * turn)
        out[f"{float(bps):g}"] = {
            "cost_bps": float(bps),
            "sharpe": float(st["sharpe"]),
            "ann_geometric_return_pct": float(st["ann_geometric_return_pct"]),
            "max_drawdown_pct": float(st["max_drawdown_pct"]),
            "avg_one_way_turnover": float(st["avg_one_way_turnover"]),
        }
    return out


def subperiod_table(
    net_returns_pct: np.ndarray,
    rf_pct: np.ndarray,
    dates: pd.DatetimeIndex,
    one_way_turnover: np.ndarray | None = None,
) -> dict[str, dict[str, float | int]]:
    ret = np.asarray(net_returns_pct, dtype=float)
    rf = np.asarray(rf_pct, dtype=float)
    d = pd.DatetimeIndex(dates)
    if len(ret) != len(d) or len(rf) != len(d):
        raise ValueError("returns, rf, and dates must have the same length")
    windows = {
        "full": np.ones(len(d), dtype=bool),
        "excl_2020_2021": ~d.year.isin([2020, 2021]),
        "excl_covid_crash": ~((d >= "2020-02-01") & (d <= "2020-12-31")),
        "first_half_2019_2022": d.year <= 2022,
        "second_half_2023_2026": d.year >= 2023,
    }
    out: dict[str, dict[str, float | int]] = {}
    for name, mask in windows.items():
        if int(mask.sum()) == 0:
            out[name] = {
                "n": 0,
                "sharpe": float("nan"),
                "ann_geometric_return_pct": float("nan"),
                "max_drawdown_pct": float("nan"),
            }
            continue
        turn = None if one_way_turnover is None else np.asarray(one_way_turnover)[mask]
        st = performance_stats(ret[mask], rf[mask], turn)
        out[name] = {
            "n": int(mask.sum()),
            "sharpe": float(st["sharpe"]),
            "ann_geometric_return_pct": float(st["ann_geometric_return_pct"]),
            "max_drawdown_pct": float(st["max_drawdown_pct"]),
        }
    return out


def seed_summary(
    perf_long: pd.DataFrame, group_cols: tuple[str, ...] = ("strategy",)
) -> pd.DataFrame:
    """Aggregate per-seed metrics to mean/std/min/max by strategy (and optional groups)."""
    required = {"strategy", "seed", "sharpe", *group_cols}
    if not required.issubset(perf_long.columns):
        raise ValueError("perf_long must contain strategy, seed, sharpe, and group columns")
    metric_cols = [
        c
        for c in (
            "sharpe",
            "ann_geometric_return_pct",
            "ann_vol_pct",
            "max_drawdown_pct",
            "cvar_5pct_month",
            "avg_one_way_turnover",
            "avg_effective_n",
            "ann_cost_drag_pct",
        )
        if c in perf_long.columns
    ]
    grouped = perf_long.groupby(list(group_cols), sort=False)
    pieces = []
    for metric in metric_cols:
        agg = (
            grouped[metric].agg(["mean", "std", "min", "max"]).add_prefix(f"{metric}_")
        )
        pieces.append(agg)
    out = pd.concat(pieces, axis=1)
    out["n_seeds"] = grouped["seed"].nunique()
    return out.reset_index()
