"""v0.4 financial-implementation layer: sector limits and capacity/market impact.

Applies a realistic implementation overlay to the saved v3 target portfolios:
a phased hard sector-concentration cap (25%), the existing 30% L1 turnover cap,
10 bps linear trading cost, and quadratic temporary market impact scaled by
trailing dollar volume. It also traces fixed-policy capacity curves across AUM.

This is an exploratory development analysis on the saved v3 policies and the
same frozen 2019-2026 test path. It does not retrain forecasts and does not
create a fresh confirmatory claim; the v1 confirmatory verdict remains REJECT.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config as C
from .data import load_adv_usd, load_dataset, split_indices
from .diagnostics import bootstrap_pvalue, holm_adjust, seed_summary
from .implementation import (
    impact_coefficients,
    load_sector_map,
    min_sector_compliance_turnover,
    phase_in_sector_bounds,
    quadratic_impact_cost_series,
    sector_exposure_diagnostics,
    sector_matrix,
    solve_constrained_overlay,
)
from .metrics import bootstrap_difference, performance_stats
from .portfolio import drift_weights
from .provenance import environment_info, git_info, sha256_file, write_manifest
from .validation import strict_json_load, validate_panel, verify_manifest
from .v2 import _json_default


@dataclass(frozen=True)
class V4Config:
    seeds: tuple[int, ...] | None = None
    sector_cap: float = 0.25
    sector_reduction_cap: float = 0.14  # aggregate over-cap reduction per month
    aum_ref_bn: float = 1.0
    aum_grid_bn: tuple[float, ...] = (0.1, 0.5, 1.0, 2.5, 5.0, 10.0)
    eta: float = 0.10
    eta_grid: tuple[float, ...] = (0.1, 0.5, 1.0, 2.5)
    tracking_scale: float = 100.0
    n_boot: int = 2000
    quick: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.sector_cap < 1.0):
            raise ValueError("sector_cap must be in (0, 1)")
        if self.sector_reduction_cap <= 0:
            raise ValueError("sector_reduction_cap must be positive")
        if self.eta < 0 or self.tracking_scale <= 0 or self.aum_ref_bn <= 0:
            raise ValueError("eta >= 0, tracking_scale > 0, aum_ref_bn > 0 required")
        if not self.eta_grid or any((not np.isfinite(e)) or e < 0 for e in self.eta_grid):
            raise ValueError("eta_grid must contain finite nonnegative values")
        if self.n_boot < 20:
            raise ValueError("n_boot must be at least 20")


QUICK_STRATEGIES = [
    "equal_weight",
    "minvar_lw_linear",
    "hrp",
    "michaud",
    "mvo_plugin",
    "mvo_ridge_factor",
    "minvar_factor",
    "dfl_adaptive_calibrated",
    "dfl_adaptive_aci",
]


def _v4_config_dict(v4cfg: V4Config, seeds: tuple[int, ...]) -> dict[str, Any]:
    out = dataclasses.asdict(v4cfg)
    out["seeds"] = list(seeds)
    out["label"] = (
        "exploratory v4 implementation overlay on verified saved v3 policies "
        "and the same frozen 2019-2026 test path"
    )
    return out


def _get_weights(z, seed: int, strategy: str) -> tuple[np.ndarray, np.ndarray]:
    keys = (f"w__{seed}__{strategy}", f"prev__{seed}__{strategy}")
    for key in keys:
        if key not in z.files:
            raise KeyError(f"v3 weights.npz missing {key}")
    return np.asarray(z[keys[0]], dtype=float), np.asarray(z[keys[1]], dtype=float)


def _validate_v4_config(
    v4cfg: V4Config, pcfg: C.PortfolioConfig, G: np.ndarray
) -> None:
    """Fail early if the overlay constraints cannot be mutually feasible."""
    if 2.0 * v4cfg.sector_reduction_cap > pcfg.turnover_cap + 1e-12:
        raise ValueError("2 * sector_reduction_cap must not exceed the L1 turnover cap")
    max_sector_capacity = sum(
        min(v4cfg.sector_cap, float(G[:, k].sum()) * pcfg.max_weight)
        for k in range(G.shape[1])
    )
    if max_sector_capacity < 1.0 - 1e-9:
        raise ValueError("sector cap and position cap cannot sum to one")
    if pcfg.min_weight * G.shape[0] > 1.0:
        raise ValueError("min_weight makes full investment infeasible")


def run_v4_experiment(
    output_dir: str | Path = "artifacts/v4",
    *,
    v4cfg: V4Config | None = None,
    verbose: bool = True,
) -> dict:
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = C.ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    v4cfg = v4cfg or V4Config()

    v3_dir = C.ROOT / "artifacts" / "v3"
    v3_results_path = v3_dir / "results.json"
    v3_weights_path = v3_dir / "weights.npz"
    v3_manifest_path = v3_dir / "manifest.json"
    for path in (v3_results_path, v3_weights_path, v3_manifest_path):
        if not path.exists():
            raise FileNotFoundError(
                f"v4 requires verified saved v3 artifacts; missing {path}. "
                "Run `calibrated-allocation run --profile v3` first."
            )
    v3_manifest_check = verify_manifest(v3_dir)
    if not v3_manifest_check["ok"]:
        raise RuntimeError(
            f"saved v3 artifacts failed manifest verification: {v3_manifest_check}"
        )
    v3_results = strict_json_load(v3_results_path)
    z = np.load(v3_weights_path, allow_pickle=True)
    strategies = list(v3_results.get("strategies", []))
    v3_seeds = [int(s) for s in v3_results["meta"]["seeds"]]
    seeds = tuple(int(s) for s in (v4cfg.seeds or v3_seeds))
    if not seeds:
        raise ValueError("at least one seed is required")
    unknown = [s for s in seeds if s not in v3_seeds]
    if unknown:
        raise ValueError(f"seeds {unknown} are not present in saved v3 artifacts")
    if v4cfg.quick:
        seeds = seeds[:1]
        strategies = [s for s in QUICK_STRATEGIES if s in strategies]

    data = load_dataset()
    panel_summary = validate_panel(data)
    adv_all = load_adv_usd(data)
    splits = split_indices(data["dates"])
    dates = data["dates"]
    bt_idx = np.where((dates >= C.WARMUP_START) & (dates <= C.TEST_END))[0]
    test_positions = np.asarray(z["test_positions"], dtype=int)
    if len(np.unique(test_positions)) != len(test_positions):
        raise ValueError("duplicate positions in v3 test_positions")
    if (
        len(test_positions) == 0
        or test_positions.min() < 0
        or test_positions.max() >= len(bt_idx)
    ):
        raise ValueError(
            "v3 test_positions out of range for the reconstructed backtest grid"
        )
    test_global = bt_idx[test_positions]
    if not np.array_equal(test_global, splits["test"]):
        raise ValueError("v3 test_positions do not match the frozen split test dates")
    n_test = len(test_global)
    if int(v3_results["meta"].get("n_test_months", -1)) != n_test:
        raise ValueError(
            "v3 results meta n_test_months does not match reconstructed test grid"
        )
    test_dates = dates[test_global]
    date_labels = [str(pd.Timestamp(d).date()) for d in test_dates]
    rf_test = np.asarray(data["rf_next"][test_global], dtype=float)
    N = len(data["universe"])
    ret_bt = np.asarray(data["ret_next"][bt_idx], dtype=float)
    sigma_bt = np.sqrt(np.maximum(np.einsum("tii->ti", data["cov_lw"][bt_idx]), 1e-12))
    adv_bt = np.asarray(adv_all[bt_idx], dtype=float)
    if ret_bt.shape != (len(bt_idx), N) or sigma_bt.shape != (len(bt_idx), N):
        raise ValueError("panel arrays do not align with reconstructed backtest grid")
    if not (
        np.isfinite(sigma_bt).all() and np.isfinite(adv_bt).all() and (adv_bt > 0).all()
    ):
        raise ValueError("sigma or ADV contains invalid values on backtest grid")
    test_position_set = set(int(x) for x in test_positions.tolist())
    test_mask = np.array(
        [j in test_position_set for j in range(len(bt_idx))], dtype=bool
    )
    pcfg = C.ExperimentConfig().portfolio
    sector_map = load_sector_map()
    mismatched = [
        t
        for t in data["universe"]
        if sector_map.get(t) != C.SECTOR_BY_TICKER.get(t)
    ]
    if mismatched:
        raise ValueError(
            "data/sector_map.csv disagrees with config.SECTOR_BY_TICKER for "
            f"{mismatched}"
        )
    G, sector_names = sector_matrix(data["universe"], sector_map)
    _validate_v4_config(v4cfg, pcfg, G)
    aum_grid = tuple(
        sorted(set(float(a) for a in v4cfg.aum_grid_bn) | {float(v4cfg.aum_ref_bn)})
    )
    if v4cfg.quick:
        aum_grid = tuple(sorted({0.1, float(v4cfg.aum_ref_bn)}))
    n_boot = 80 if v4cfg.quick else int(v4cfg.n_boot)

    if verbose:
        print(
            f"v4 overlay: {len(strategies)} strategies x {len(seeds)} seeds; "
            f"sector cap {v4cfg.sector_cap:.0%}, max monthly over-cap reduction "
            f"{v4cfg.sector_reduction_cap:.0%}, ref AUM ${v4cfg.aum_ref_bn:g}bn, eta {v4cfg.eta}",
            flush=True,
        )

    perf_rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []
    capacity_rows: list[dict[str, Any]] = []
    impact_rows: list[dict[str, Any]] = []
    sector_rows: list[dict[str, Any]] = []
    overlay_weights_save: dict[str, np.ndarray] = {
        "test_dates": np.array(date_labels, dtype=object),
        "test_positions": test_positions,
    }
    binding_count_test = 0
    binding_total_test = 0
    max_overlay_turnover = 0.0
    max_overlay_turnover_violation = 0.0
    overlay_turnover_violations = 0
    n_overlay_solves = 0

    for seed in seeds:
        if verbose:
            print(f"=== v4 seed {seed} ===", flush=True)
        for strategy in strategies:
            if verbose:
                print(f"  overlay {strategy}...", flush=True)
            base_w, base_wp = _get_weights(z, seed, strategy)
            if base_w.shape != (len(bt_idx), N) or base_wp.shape != base_w.shape:
                raise ValueError(
                    f"unexpected weight shape for seed {seed}, {strategy}: "
                    f"{base_w.shape} vs {(len(bt_idx), N)}"
                )
            if not (np.isfinite(base_w).all() and np.isfinite(base_wp).all()):
                raise ValueError("non-finite v3 weights")

            base_turn = np.abs(base_w - base_wp).sum(axis=1)
            base_gross = np.sum(base_w * ret_bt, axis=1)
            base_linear_net = base_gross - pcfg.cost_pct * base_turn
            base_test_w = base_w[test_positions]
            base_test_exp = base_test_w @ G
            base_test_max = base_test_exp.max(axis=1)
            base_breach_freq = float(np.mean(base_test_max > v4cfg.sector_cap + 1e-6))
            base_min_l1 = min_sector_compliance_turnover(
                base_test_w, G, v4cfg.sector_cap
            )
            base_sec = sector_exposure_diagnostics(base_test_w, G)

            # Sequential sector-compliant overlay. Warm-up months are included so
            # the overlay can phase into compliance before the test window.
            ov_w = np.zeros_like(base_w)
            ov_wp = np.zeros_like(base_w)
            binding_path = np.zeros(len(bt_idx), dtype=bool)
            w_prev = base_wp[0].copy()
            for j, t in enumerate(bt_idx):
                ov_wp[j] = w_prev
                bounds, required_l1 = phase_in_sector_bounds(
                    w_prev,
                    G,
                    v4cfg.sector_cap,
                    v4cfg.sector_reduction_cap,
                )
                if required_l1 > pcfg.turnover_cap + 1e-9:
                    raise RuntimeError("phase-in required turnover exceeds the cap")
                coef = impact_coefficients(
                    sigma_bt[j], adv_bt[j], v4cfg.aum_ref_bn * 1e9, v4cfg.eta
                )
                w = solve_constrained_overlay(
                    base_w[j],
                    w_prev,
                    pcfg,
                    G,
                    bounds,
                    coef,
                    tracking_scale=v4cfg.tracking_scale,
                )
                ov_w[j] = w
                n_overlay_solves += 1
                turnover_j = float(np.abs(w - w_prev).sum())
                max_overlay_turnover = max(max_overlay_turnover, turnover_j)
                max_overlay_turnover_violation = max(
                    max_overlay_turnover_violation,
                    turnover_j - pcfg.turnover_cap,
                )
                if turnover_j > pcfg.turnover_cap + 5e-4:
                    overlay_turnover_violations += 1
                exposure_j = w @ G
                binding_path[j] = bool(np.any(exposure_j >= bounds - 2e-4))
                w_prev = drift_weights(w, ret_bt[j])

            ov_turn = np.abs(ov_w - ov_wp).sum(axis=1)
            ov_gross = np.sum(ov_w * ret_bt, axis=1)
            ov_test_w = ov_w[test_positions]
            ov_test_exp = ov_test_w @ G
            ov_test_max = ov_test_exp.max(axis=1)
            ov_breach_freq = float(np.mean(ov_test_max > v4cfg.sector_cap + 2e-4))
            ov_bind_freq = float(np.mean(binding_path[test_mask]))
            binding_count_test += int(binding_path[test_mask].sum())
            binding_total_test += int(test_mask.sum())
            ov_sec = sector_exposure_diagnostics(ov_test_w, G)
            ov_pre_test_w = ov_wp[test_positions]
            ov_pre_exp = ov_pre_test_w @ G
            ov_pre_max = ov_pre_exp.max(axis=1)
            ov_pre_breach_freq = float(np.mean(ov_pre_max > v4cfg.sector_cap + 2e-4))
            ov_pre_avg_max = float(np.mean(ov_pre_max))
            ov_pre_max_sector = float(np.max(ov_pre_max))
            track_l1 = np.abs(ov_test_w - base_test_w).sum(axis=1)

            overlay_weights_save[f"w__{seed}__{strategy}"] = ov_w
            overlay_weights_save[f"prev__{seed}__{strategy}"] = ov_wp
            sector_rows.append(
                {
                    "strategy": strategy,
                    "seed": int(seed),
                    "sector_cap": float(v4cfg.sector_cap),
                    "sector_reduction_cap": float(v4cfg.sector_reduction_cap),
                    "turnover_cap": float(pcfg.turnover_cap),
                    "base_avg_max_sector": float(base_sec["avg_max_sector"]),
                    "overlay_avg_max_sector": float(ov_sec["avg_max_sector"]),
                    "base_max_sector": float(base_sec["max_sector"]),
                    "overlay_max_sector": float(ov_sec["max_sector"]),
                    "base_breach_freq": base_breach_freq,
                    "overlay_breach_freq": ov_breach_freq,
                    "overlay_bind_freq": ov_bind_freq,
                    "overlay_pretrade_avg_max_sector": ov_pre_avg_max,
                    "overlay_pretrade_max_sector": ov_pre_max_sector,
                    "overlay_pretrade_breach_freq": ov_pre_breach_freq,
                    "mean_tracking_l1": float(track_l1.mean()),
                    "max_tracking_l1": float(track_l1.max()),
                    "base_median_min_l1_comply": float(np.median(base_min_l1)),
                    "base_max_min_l1_comply": float(np.max(base_min_l1)),
                    "base_frac_min_l1_gt_turnover_cap": float(
                        np.mean(base_min_l1 > pcfg.turnover_cap + 1e-9)
                    ),
                    "base_breach_at_test_start": bool(
                        base_test_max[0] > v4cfg.sector_cap + 1e-6
                    ),
                    "overlay_breach_at_test_start": bool(
                        ov_test_max[0] > v4cfg.sector_cap + 2e-4
                    ),
                    "overlay_breach_at_test_end": bool(
                        ov_test_max[-1] > v4cfg.sector_cap + 2e-4
                    ),
                }
            )

            # Capacity grid on base and overlay fixed policies.
            for path_name, w_path, wp_path, turn, gross in (
                ("base", base_w, base_wp, base_turn, base_gross),
                ("overlay", ov_w, ov_wp, ov_turn, ov_gross),
            ):
                for aum_bn in aum_grid:
                    imp = quadratic_impact_cost_series(
                        w_path,
                        wp_path,
                        sigma_bt,
                        adv_bt,
                        aum_bn * 1e9,
                        v4cfg.eta,
                    )
                    net = gross - pcfg.cost_pct * turn - imp
                    st = performance_stats(
                        net[test_positions], rf_test, 0.5 * turn[test_positions]
                    )
                    st["avg_impact_cost_pct_month"] = float(imp[test_positions].mean())
                    st["ann_impact_drag_pct"] = float(12.0 * imp[test_positions].mean())
                    capacity_rows.append(
                        {
                            "strategy": strategy,
                            "seed": int(seed),
                            "path": path_name,
                            "aum_bn": float(aum_bn),
                            **st,
                        }
                    )
                    if abs(aum_bn - v4cfg.aum_ref_bn) < 1e-12:
                        variant = "base_impact" if path_name == "base" else "overlay"
                        perf_rows.append(
                            {
                                "strategy": strategy,
                                "seed": int(seed),
                                "variant": variant,
                                "aum_bn": float(aum_bn),
                                **st,
                            }
                        )
                        for jj, pos in enumerate(test_positions):
                            monthly_rows.append(
                                {
                                    "seed": int(seed),
                                    "date": date_labels[jj],
                                    "strategy": strategy,
                                    "variant": variant,
                                    "net_return_pct": float(net[pos]),
                                    "gross_return_pct": float(gross[pos]),
                                    "turnover_l1": float(turn[pos]),
                                    "impact_cost_pct": float(imp[pos]),
                                }
                            )
                for eta in v4cfg.eta_grid:
                    for aum_bn in sorted(
                        {float(v4cfg.aum_ref_bn), float(max(aum_grid))}
                    ):
                        imp_eta = quadratic_impact_cost_series(
                            w_path,
                            wp_path,
                            sigma_bt,
                            adv_bt,
                            aum_bn * 1e9,
                            float(eta),
                        )
                        net_eta = gross - pcfg.cost_pct * turn - imp_eta
                        st_eta = performance_stats(
                            net_eta[test_positions],
                            rf_test,
                            0.5 * turn[test_positions],
                        )
                        impact_rows.append(
                            {
                                "strategy": strategy,
                                "seed": int(seed),
                                "path": path_name,
                                "eta": float(eta),
                                "aum_bn": float(aum_bn),
                                "sharpe": float(st_eta["sharpe"]),
                                "ann_geometric_return_pct": float(
                                    st_eta["ann_geometric_return_pct"]
                                ),
                                "max_drawdown_pct": float(
                                    st_eta["max_drawdown_pct"]
                                ),
                                "avg_impact_cost_pct_month": float(
                                    imp_eta[test_positions].mean()
                                ),
                                "ann_impact_drag_pct": float(
                                    12.0 * imp_eta[test_positions].mean()
                                ),
                            }
                        )

            st_lin = performance_stats(
                base_linear_net[test_positions],
                rf_test,
                0.5 * base_turn[test_positions],
            )
            perf_rows.append(
                {
                    "strategy": strategy,
                    "seed": int(seed),
                    "variant": "base_linear",
                    "aum_bn": 0.0,
                    **st_lin,
                }
            )
            for jj, pos in enumerate(test_positions):
                monthly_rows.append(
                    {
                        "seed": int(seed),
                        "date": date_labels[jj],
                        "strategy": strategy,
                        "variant": "base_linear",
                        "net_return_pct": float(base_linear_net[pos]),
                        "gross_return_pct": float(base_gross[pos]),
                        "turnover_l1": float(base_turn[pos]),
                        "impact_cost_pct": 0.0,
                    }
                )

        if verbose:
            print(
                f"  seed {seed} complete ({time.time() - started:.1f}s elapsed)",
                flush=True,
            )

    # Assemble tables.
    perf_long = pd.DataFrame(perf_rows)
    perf_summary = seed_summary(perf_long, group_cols=("strategy", "variant"))
    perf_long.to_csv(output_dir / "performance_by_seed.csv", index=False)
    perf_summary.to_csv(output_dir / "performance_summary.csv", index=False)
    monthly_long = pd.DataFrame(monthly_rows)
    monthly_long.to_csv(output_dir / "monthly_returns_overlay.csv", index=False)

    variants = ("base_linear", "base_impact", "overlay")
    avg_rows: list[dict[str, Any]] = []
    avg_net: dict[tuple[str, str], np.ndarray] = {}
    for strategy in strategies:
        for variant in variants:
            sub = monthly_long[
                (monthly_long["strategy"] == strategy)
                & (monthly_long["variant"] == variant)
            ]
            piv = sub.pivot_table(index="date", columns="seed", values="net_return_pct")
            piv = piv.reindex(date_labels)
            if piv.isna().any().any():
                raise ValueError(f"incomplete monthly panel for {strategy}/{variant}")
            arr = piv.mean(axis=1).to_numpy(dtype=float)
            avg_net[(strategy, variant)] = arr
            turn_by_date = (
                sub.groupby("date")["turnover_l1"].mean().reindex(date_labels)
            )
            imp_by_date = (
                sub.groupby("date")["impact_cost_pct"].mean().reindex(date_labels)
            )
            if turn_by_date.isna().any() or imp_by_date.isna().any():
                raise ValueError(f"incomplete cost panel for {strategy}/{variant}")
            turn_arr = turn_by_date.to_numpy(dtype=float)
            imp_arr = imp_by_date.to_numpy(dtype=float)
            st = performance_stats(arr, rf_test, 0.5 * turn_arr)
            st["avg_impact_cost_pct_month"] = float(imp_arr.mean())
            st["ann_impact_drag_pct"] = float(12.0 * imp_arr.mean())
            avg_rows.append(
                {
                    "strategy": strategy,
                    "variant": variant,
                    "aum_bn": 0.0
                    if variant == "base_linear"
                    else float(v4cfg.aum_ref_bn),
                    **st,
                }
            )
    avg_perf = pd.DataFrame(avg_rows)
    avg_perf.to_csv(output_dir / "performance_seed_averaged.csv", index=False)

    # Paired moving-block bootstrap on seed-averaged monthly net returns.
    contrasts = (
        ("overlay_vs_base_impact", "overlay", "base_impact"),
        ("base_impact_vs_base_linear", "base_impact", "base_linear"),
    )
    delta_rows: list[dict[str, Any]] = []
    for label, a, b in contrasts:
        family_rows: list[dict[str, Any]] = []
        for strategy in strategies:
            bo = bootstrap_difference(
                avg_net[(strategy, a)],
                avg_net[(strategy, b)],
                rf_test,
                n_boot=n_boot,
                block=6,
                seed=20261218,
            )
            bo["p_raw"] = bootstrap_pvalue(bo["delta_sharpe_prob_gt0"])
            row = {"strategy": strategy, "contrast": label, **bo}
            family_rows.append(row)
        adj = holm_adjust({r["strategy"]: r["p_raw"] for r in family_rows})
        for row in family_rows:
            row["p_holm"] = adj[row["strategy"]]["p_holm"]
            delta_rows.append(row)
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(output_dir / "overlay_delta.csv", index=False)

    cap_df = pd.DataFrame(capacity_rows)
    cap_df.to_csv(output_dir / "capacity_curves.csv", index=False)
    cap_summary = cap_df.groupby(["strategy", "path", "aum_bn"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        sharpe_mean=("sharpe", "mean"),
        sharpe_std=("sharpe", "std"),
        ann_geometric_return_pct_mean=("ann_geometric_return_pct", "mean"),
        max_drawdown_pct_mean=("max_drawdown_pct", "mean"),
        avg_one_way_turnover_mean=("avg_one_way_turnover", "mean"),
        avg_impact_cost_pct_month_mean=("avg_impact_cost_pct_month", "mean"),
        avg_impact_drag_pct_ann_mean=("ann_impact_drag_pct", "mean"),
    )
    cap_summary.to_csv(output_dir / "capacity_summary.csv", index=False)

    impact_df = pd.DataFrame(impact_rows)
    impact_df.to_csv(output_dir / "impact_sensitivity_by_seed.csv", index=False)
    impact_summary = impact_df.groupby(
        ["strategy", "path", "eta", "aum_bn"], as_index=False
    ).agg(
        n_seeds=("seed", "nunique"),
        sharpe_mean=("sharpe", "mean"),
        sharpe_std=("sharpe", "std"),
        ann_geometric_return_pct_mean=("ann_geometric_return_pct", "mean"),
        max_drawdown_pct_mean=("max_drawdown_pct", "mean"),
        avg_impact_cost_pct_month_mean=("avg_impact_cost_pct_month", "mean"),
        avg_impact_drag_pct_ann_mean=("ann_impact_drag_pct", "mean"),
    )
    impact_summary.to_csv(output_dir / "impact_sensitivity.csv", index=False)

    sec_df = pd.DataFrame(sector_rows)
    sec_summary = sec_df.groupby("strategy", as_index=False).agg(
        n_seeds=("seed", "nunique"),
        base_avg_max_sector=("base_avg_max_sector", "mean"),
        overlay_avg_max_sector=("overlay_avg_max_sector", "mean"),
        base_max_sector=("base_max_sector", "mean"),
        overlay_max_sector=("overlay_max_sector", "mean"),
        base_breach_freq=("base_breach_freq", "mean"),
        overlay_breach_freq=("overlay_breach_freq", "mean"),
        overlay_bind_freq=("overlay_bind_freq", "mean"),
        overlay_pretrade_avg_max_sector=("overlay_pretrade_avg_max_sector", "mean"),
        overlay_pretrade_max_sector=("overlay_pretrade_max_sector", "mean"),
        overlay_pretrade_breach_freq=("overlay_pretrade_breach_freq", "mean"),
        mean_tracking_l1=("mean_tracking_l1", "mean"),
        max_tracking_l1=("max_tracking_l1", "mean"),
        base_median_min_l1_comply=("base_median_min_l1_comply", "mean"),
        base_max_min_l1_comply=("base_max_min_l1_comply", "mean"),
        base_frac_min_l1_gt_turnover_cap=("base_frac_min_l1_gt_turnover_cap", "mean"),
    )
    sec_summary["sector_cap"] = float(v4cfg.sector_cap)
    sec_summary.to_csv(output_dir / "sector_exposure.csv", index=False)
    sec_df.to_csv(output_dir / "sector_exposure_by_seed.csv", index=False)
    np.savez_compressed(output_dir / "overlay_weights.npz", **overlay_weights_save)

    perf_head = avg_perf.sort_values(
        ["variant", "sharpe"], ascending=[True, False]
    ).to_dict(orient="records")
    git_state = git_info(C.ROOT)
    results: dict[str, Any] = {
        "meta": {
            "schema": "calibrated-allocation-v4-implementation-v1",
            "profile": "v4-implementation-overlay",
            "label": (
                "exploratory implementation overlay on verified saved v3 policies and "
                "the same frozen 2019-2026 test path; not confirmatory"
            ),
            "git": git_state,
            "git_commit": git_state.get("commit", "unknown"),
            "run_date": pd.Timestamp.now().isoformat(),
            "seeds": list(seeds),
            "strategies": list(strategies),
            "n_test_months": int(n_test),
            "test_start": date_labels[0],
            "test_end": date_labels[-1],
            "panel": panel_summary,
            "liquidity": {
                "median_adv_usd": float(np.median(adv_bt[test_mask])),
                "min_adv_usd": float(adv_bt[test_mask].min()),
                "max_adv_usd": float(adv_bt[test_mask].max()),
                "adv_proxy": "trailing 63-trading-day median of adjusted close times reported volume",
            },
            "v3_run_date": v3_results.get("meta", {}).get("run_date"),
            "v3_manifest_verified": True,
            "v3_manifest_outputs": int(v3_manifest_check["n_outputs"]),
            "input_sha256": {
                "panel_npz": sha256_file(C.DATA_PROCESSED / "panel.npz"),
                "adv_usd_npz": sha256_file(C.DATA_PROCESSED / "adv_usd.npz"),
                "v3_results_json": sha256_file(v3_results_path),
                "v3_weights_npz": sha256_file(v3_weights_path),
                "v3_manifest_json": sha256_file(v3_manifest_path),
                "sector_map_csv": sha256_file(C.ROOT / "data" / "sector_map.csv"),
            },
        },
        "config": _v4_config_dict(v4cfg, seeds),
        "sectors": sector_names,
        "summary": {
            "n_overlay_solves": int(n_overlay_solves),
            "overlay_phase_bound_binding_freq_test": float(
                binding_count_test / max(binding_total_test, 1)
            ),
            "max_overlay_turnover_l1": float(max_overlay_turnover),
            "overlay_turnover_cap": float(pcfg.turnover_cap),
            "max_overlay_turnover_cap_excess": float(max_overlay_turnover_violation),
            "overlay_turnover_cap_violations": int(overlay_turnover_violations),
            "mean_base_breach_freq": float(sec_summary["base_breach_freq"].mean()),
            "mean_overlay_breach_freq": float(
                sec_summary["overlay_breach_freq"].mean()
            ),
            "mean_overlay_pretrade_breach_freq": float(
                sec_summary["overlay_pretrade_breach_freq"].mean()
            ),
            "mean_overlay_pretrade_avg_max_sector": float(
                sec_summary["overlay_pretrade_avg_max_sector"].mean()
            ),
            "max_overlay_pretrade_sector": float(
                sec_df["overlay_pretrade_max_sector"].max()
            ),
        },
        "performance_seed_averaged": perf_head,
        "sector_exposure": sec_summary.to_dict(orient="records"),
        "overlay_delta": delta_rows,
        "runtime_seconds": float(time.time() - started),
    }
    results_text = json.dumps(results, indent=2, default=_json_default, allow_nan=False)
    (output_dir / "results.json").write_text(results_text, encoding="utf-8")
    (output_dir / "environment.json").write_text(
        json.dumps(environment_info(), indent=2, allow_nan=False), encoding="utf-8"
    )

    from .reporting_v4 import write_v4_report

    report_path = write_v4_report(
        output_dir,
        results,
        avg_perf,
        perf_summary,
        sec_summary,
        delta_df,
        cap_summary,
        impact_summary,
    )
    write_manifest(
        output_dir,
        root=C.ROOT,
        config=results["config"],
        input_paths=[
            C.DATA_PROCESSED / "panel.npz",
            C.DATA_PROCESSED / "adv_usd.npz",
            C.DATA_PROCESSED / "universe.csv",
            C.ROOT / "data" / "sector_map.csv",
            v3_weights_path,
            v3_results_path,
            v3_manifest_path,
        ],
        started_at=started,
        extra={
            "profile": "v4-implementation-overlay",
            "exploratory": True,
            "report": str(report_path.relative_to(output_dir)),
        },
    )
    return results
