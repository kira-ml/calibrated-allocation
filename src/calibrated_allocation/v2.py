"""Flagship v2 development profile: stronger baseline, calibration, and seed variance.

The v1 pre-registered confirmatory artifacts are intentionally preserved. This module
runs an explicitly *exploratory/development* v2 suite on the same frozen panel/splits,
adding: a ridge plug-in comparator, state-dependent quantile-pretrained radius head,
Mondrian regime-conditional conformal radius, multi-seed replication, turnover/cost
sensitivity, and Holm-adjusted multiple comparisons.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from . import config as C
from .conformal import (
    apply_mondrian_radius,
    calibrate_mondrian_adaptive_radius,
    coverage_report,
)
from .data import load_dataset, split_indices
from .diagnostics import (
    bootstrap_pvalue,
    cost_sensitivity,
    holm_adjust,
    seed_summary,
    subperiod_table,
)
from .experiment import (
    FORECAST_STRATEGIES,
    STRATEGIES,
    _strategy_weight,
    compute_conformal,
    forecast_quality,
    prepare_projections,
)
from .metrics import bootstrap_difference, performance_stats
from .models import (
    fit_ridge_forecaster,
    predict_mu,
    predict_radius,
    train_dfl,
    train_mse,
    train_scale_quantile,
)
from .portfolio import (
    drift_weights,
    equal_weight,
    solve_mvo,
)
from .provenance import environment_info, write_manifest
from .validation import strict_json_load, validate_panel


@dataclass(frozen=True)
class V2Config:
    seeds: tuple[int, ...] = (20261217, 20261218, 20261219)
    scale_pretrain_epochs: int = 400
    scale_lr: float = 3e-3
    scale_weight_decay: float = 1e-2
    ridge_alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
    n_boot: int = 2000
    cost_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 50.0)
    mondrian_min_regime_calib: int = 5
    quick: bool = False


V2_EXTRA_STRATEGIES = ["mvo_ridge_plugin", "dfl_adaptive_mondrian"]
V2_STRATEGIES = list(STRATEGIES) + V2_EXTRA_STRATEGIES


def _config_dict(expcfg: C.ExperimentConfig, v2cfg: V2Config) -> dict[str, Any]:
    return {
        "profile": "v2-development",
        "portfolio": dataclasses.asdict(expcfg.portfolio),
        "model": dataclasses.asdict(expcfg.model),
        "experiment": dataclasses.asdict(expcfg),
        "v2": {**dataclasses.asdict(v2cfg), "seeds": list(v2cfg.seeds)},
    }


def _precompute_michaud(
    data, bt_idx, expcfg: C.ExperimentConfig, pcfg: C.PortfolioConfig, verbose: bool
) -> dict[int, np.ndarray]:
    from .baselines import michaud_target_weights

    t0 = time.time()
    targets: dict[int, np.ndarray] = {}
    for t in bt_idx:
        rng = np.random.default_rng(expcfg.seed + int(t))
        targets[int(t)] = michaud_target_weights(
            data["monthly_hist"][int(t)], pcfg, n_resamples=expcfg.n_bootstrap, rng=rng
        )
    if verbose:
        print(f"  Michaud targets done in {time.time() - t0:.1f}s", flush=True)
    return targets


def _v2_backtest(
    data: dict,
    splits: dict,
    models: dict,
    conf: dict,
    proj: dict,
    pcfg: C.PortfolioConfig,
    mcfg: C.ModelConfig,
    mu_ridge: np.ndarray,
    radius_mondrian: np.ndarray,
    michaud_targets: dict[int, np.ndarray],
    *,
    verbose: bool = False,
) -> tuple[
    dict[str, dict],
    dict[str, dict[str, np.ndarray]],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    dates = data["dates"]
    bt_idx = np.where((dates >= C.WARMUP_START) & (dates <= C.TEST_END))[0]
    test_set = set(splits["test"].tolist())
    test_positions = np.array([j for j, t in enumerate(bt_idx) if int(t) in test_set])
    test_global = bt_idx[test_positions]
    N = len(data["universe"])
    w_eq = equal_weight(N)

    weights = {s: np.zeros((len(bt_idx), N)) for s in V2_STRATEGIES}
    prev_weights = {s: np.zeros((len(bt_idx), N)) for s in V2_STRATEGIES}
    w_prev = {s: w_eq.copy() for s in V2_STRATEGIES}

    for j, t in enumerate(bt_idx):
        t = int(t)
        cov = data["cov_lw"][t]
        for s in V2_STRATEGIES:
            prev_weights[s][j] = w_prev[s]
            if s == "mvo_ridge_plugin":
                w = solve_mvo(mu_ridge[t], cov, w_prev[s], pcfg)
            elif s == "dfl_adaptive_mondrian":
                w = solve_mvo(
                    models["mu_ad"][t],
                    cov,
                    w_prev[s],
                    pcfg,
                    robust_radius=float(radius_mondrian[t]),
                    L=proj["L_factor"][t],
                )
            else:
                w, _, _ = _strategy_weight(
                    s,
                    t,
                    data,
                    w_prev[s],
                    pcfg,
                    mcfg,
                    models,
                    conf,
                    proj,
                    michaud_targets,
                )
            weights[s][j] = w
            w_prev[s] = drift_weights(w, data["ret_next"][t])

    perf: dict[str, dict] = {}
    series: dict[str, dict[str, np.ndarray]] = {}
    net_test: dict[str, np.ndarray] = {}
    turn_test: dict[str, np.ndarray] = {}
    for s in V2_STRATEGIES:
        w_all = weights[s]
        wp_all = prev_weights[s]
        turn = np.abs(w_all - wp_all).sum(axis=1)
        gross = np.sum(w_all * data["ret_next"][bt_idx], axis=1)
        net = gross - pcfg.cost_pct * turn
        oneway = 0.5 * turn
        risk = (
            0.5
            * pcfg.gamma
            * np.einsum("ti,tij,tj->t", w_all, data["cov_lw"][bt_idx], w_all)
        )
        st = performance_stats(
            net[test_positions], data["rf_next"][test_global], oneway[test_positions]
        )
        st["avg_turnover_l1"] = float(turn[test_positions].mean())
        st["avg_cost_pct_month"] = float(pcfg.cost_pct * turn[test_positions].mean())
        st["ann_cost_drag_pct"] = float(
            pcfg.cost_pct * turn[test_positions].mean() * 12.0
        )
        st["avg_risk_penalty_pct"] = float(risk[test_positions].mean())
        st["avg_effective_n"] = float(
            np.mean(
                1.0 / np.clip(np.sum(w_all[test_positions] ** 2, axis=1), 1e-12, None)
            )
        )
        perf[s] = st
        series[s] = {
            "net_return_pct": net[test_positions],
            "gross_return_pct": gross[test_positions],
            "turnover_l1": turn[test_positions],
            "one_way_turnover": oneway[test_positions],
            "risk_penalty_pct": risk[test_positions],
            "excess_return_pct": net[test_positions] - data["rf_next"][test_global],
        }
        net_test[s] = net[test_positions]
        turn_test[s] = turn[test_positions]
    return perf, series, weights, prev_weights


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            pass
    return str(obj)


def _metrics_dict(stats: dict) -> dict:
    return {
        "sharpe": stats["sharpe"],
        "ann_geometric_return_pct": stats["ann_geometric_return_pct"],
        "ann_vol_pct": stats["ann_vol_pct"],
        "max_drawdown_pct": stats["max_drawdown_pct"],
        "cvar_5pct_month": stats["cvar_5pct_month"],
        "avg_one_way_turnover": stats["avg_one_way_turnover"],
        "avg_effective_n": stats["avg_effective_n"],
        "ann_cost_drag_pct": stats["ann_cost_drag_pct"],
    }


def run_v2_experiment(
    output_dir: str | Path = "artifacts/v2",
    *,
    v2cfg: V2Config | None = None,
    expcfg: C.ExperimentConfig | None = None,
    verbose: bool = True,
) -> dict:
    """Run the exploratory v2 development suite and write self-contained artifacts."""
    torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:  # noqa: BLE001
        pass

    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = C.ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    v2cfg = v2cfg or V2Config()
    expcfg = expcfg or C.ExperimentConfig()
    pcfg, base_mcfg = expcfg.portfolio, expcfg.model

    data = load_dataset()
    panel_summary = validate_panel(data)
    splits = split_indices(data["dates"])
    if verbose:
        print(f"Panel validated: {panel_summary}", flush=True)
    proj = prepare_projections(data, base_mcfg.ambiguity_factors)
    tr = splits["train"]
    X_tr = data["X"][tr]
    y_tr = data["target"][tr]
    ret_tr = data["ret_next"][tr]
    cov_tr = data["cov_lw"][tr]
    R_tr = proj["B_full"][tr]
    A_tr = proj["A_factor"][tr]
    B_tr = proj["B_factor"][tr]
    state_z = data["state_z"]
    state_z_tr = state_z[tr]
    regimes_all = np.where(state_z[:, 2] > 0.0, "high_vol", "low_vol")
    regimes_cal = regimes_all[splits["calib"]]
    regimes_test = regimes_all[splits["test"]]

    dates = data["dates"]
    bt_idx = np.where((dates >= C.WARMUP_START) & (dates <= C.TEST_END))[0]
    test_set = set(splits["test"].tolist())
    test_positions = np.array([j for j, t in enumerate(bt_idx) if int(t) in test_set])
    test_global = bt_idx[test_positions]
    test_dates = dates[test_global]
    rf_test = data["rf_next"][test_global]
    michaud_targets = _precompute_michaud(data, bt_idx, expcfg, pcfg, verbose)

    # Ridge comparator: alpha selected only on a training tail.
    mu_ridge, ridge_info = fit_ridge_forecaster(
        X_tr,
        y_tr,
        data["X"],
        alphas=v2cfg.ridge_alphas,
        val_months=base_mcfg.mse_val_months,
    )
    if verbose:
        print("  Ridge comparator:", ridge_info, flush=True)

    perf_rows: list[dict] = []
    monthly_rows: list[dict] = []
    weights_all: dict[str, np.ndarray] = {
        "bt_dates": np.array([str(dates[t].date()) for t in bt_idx]),
        "test_positions": test_positions,
    }
    seed_records: list[dict] = []
    calib_records: list[dict] = []
    net_by_seed: dict[str, dict[int, np.ndarray]] = {s: {} for s in V2_STRATEGIES}
    gross_by_seed: dict[str, dict[int, np.ndarray]] = {s: {} for s in V2_STRATEGIES}
    turn_by_seed: dict[str, dict[int, np.ndarray]] = {s: {} for s in V2_STRATEGIES}

    seeds = (
        (int(v2cfg.seeds[0]),) if v2cfg.quick else tuple(int(s) for s in v2cfg.seeds)
    )
    for seed in seeds:
        t_seed = time.time()
        mcfg = dataclasses.replace(base_mcfg, seed=seed)
        if verbose:
            print(
                f"=== v2 seed {seed}: MSE + DFL deterministic + DFL adaptive ===",
                flush=True,
            )
        mse_model, mse_hist, mse_info = train_mse(X_tr, y_tr, mcfg)
        mu_mse = predict_mu(mse_model, data["X"])
        disp = np.log(np.clip(mu_mse.std(axis=1), 1e-6, None))
        disp_mean = float(disp[tr].mean())
        disp_std = float(disp[tr].std() + 1e-12)

        det_model, _, det_hist, det_info = train_dfl(
            mse_model,
            X_tr,
            state_z_tr,
            disp_mean,
            disp_std,
            y_tr,
            ret_tr,
            cov_tr,
            R_tr,
            None,
            A_tr,
            pcfg,
            mcfg,
            adaptive=False,
            verbose=False,
        )
        mu_det = predict_mu(det_model, data["X"])

        scale0, qhist = train_scale_quantile(
            state_z_tr,
            mu_mse[tr],
            y_tr,
            A_tr,
            disp_mean,
            disp_std,
            alpha=mcfg.coverage_alpha,
            n_factors=mcfg.ambiguity_factors,
            epochs=20 if v2cfg.quick else v2cfg.scale_pretrain_epochs,
            lr=v2cfg.scale_lr,
            weight_decay=v2cfg.scale_weight_decay,
            seed=seed + 101,
            verbose=False,
        )
        ad_model, scale_net, ad_hist, ad_info = train_dfl(
            mse_model,
            X_tr,
            state_z_tr,
            disp_mean,
            disp_std,
            y_tr,
            ret_tr,
            cov_tr,
            R_tr,
            B_tr,
            A_tr,
            pcfg,
            mcfg,
            adaptive=True,
            verbose=False,
            scale_init_state=scale0.state_dict(),
        )
        mu_ad = predict_mu(ad_model, data["X"])
        raw_radius = predict_radius(scale_net, state_z, mu_ad, disp_mean, disp_std)

        models = {
            "mu_mse": mu_mse,
            "mu_det": mu_det,
            "mu_ad": mu_ad,
            "raw_radius": raw_radius,
        }
        conf = compute_conformal(data, splits, models, mcfg, proj)
        mon = calibrate_mondrian_adaptive_radius(
            mu_ad[splits["calib"]],
            raw_radius[splits["calib"]],
            data["target"][splits["calib"]],
            data["cov_lw"][splits["calib"]],
            regimes_cal,
            mcfg.ambiguity_factors,
            mcfg.coverage_alpha,
            v2cfg.mondrian_min_regime_calib,
        )
        radius_mondrian = apply_mondrian_radius(
            raw_radius, regimes_all, mon["q_by_regime"], mon["pooled_quantile"]
        )
        mon_coverage = coverage_report(
            conf["test_scores_ad_factor"],
            radius_mondrian[splits["test"]],
            test_dates,
            regimes_test,
        )

        perf, series, weights, prev_weights = _v2_backtest(
            data,
            splits,
            models,
            conf,
            proj,
            pcfg,
            mcfg,
            mu_ridge,
            radius_mondrian,
            michaud_targets,
            verbose=False,
        )
        for s in V2_STRATEGIES:
            row = {"strategy": s, "seed": seed}
            row.update(_metrics_dict(perf[s]))
            perf_rows.append(row)
            net_by_seed[s][seed] = series[s]["net_return_pct"]
            gross_by_seed[s][seed] = series[s]["gross_return_pct"]
            turn_by_seed[s][seed] = series[s]["turnover_l1"]
            weights_all[f"w__{seed}__{s}"] = weights[s]
            weights_all[f"prev__{seed}__{s}"] = prev_weights[s]
            for jj, d in enumerate(test_dates):
                monthly_rows.append(
                    {
                        "seed": seed,
                        "date": str(pd.Timestamp(d).date()),
                        "strategy": s,
                        "net_return_pct": float(series[s]["net_return_pct"][jj]),
                        "gross_return_pct": float(series[s]["gross_return_pct"][jj]),
                        "turnover_l1": float(series[s]["turnover_l1"][jj]),
                    }
                )

        factor_cov = conf["coverage"]["dfl_adaptive_factor"]
        radius_test = conf["radius_adaptive"][splits["test"]]
        radius_raw_test = raw_radius[splits["test"]]
        calib_records.append(
            {
                "seed": seed,
                "factor_coverage": factor_cov["coverage"],
                "factor_coverage_by_regime": factor_cov.get("by_regime", {}),
                "full_score_coverage_under_factor_radius": conf["coverage"][
                    "dfl_adaptive_full_score_under_factor_radius"
                ]["coverage"],
                "mondrian_coverage": mon_coverage["coverage"],
                "mondrian_coverage_by_regime": mon_coverage.get("by_regime", {}),
                "raw_radius_mean_calib": float(raw_radius[splits["calib"]].mean()),
                "final_radius_mean_test": float(radius_test.mean()),
                "final_radius_std_test": float(radius_test.std(ddof=0)),
                "final_radius_cv_test": float(
                    radius_test.std(ddof=0) / max(radius_test.mean(), 1e-12)
                ),
                "raw_radius_cv_test": float(
                    radius_raw_test.std(ddof=0) / max(radius_raw_test.mean(), 1e-12)
                ),
                "radius_mondrian_by_regime": mon["q_by_regime"],
                "radius_mondrian_pooled_q": mon["pooled_quantile"],
                "scale_pretrain_pinball_final": float(qhist[-1]),
            }
        )
        seed_records.append(
            {
                "seed": seed,
                "mse_info": mse_info,
                "dfl_det_info": det_info,
                "dfl_adaptive_info": ad_info,
                "scale_pretrain_final": float(qhist[-1]),
                "forecast_quality": {
                    "mse": forecast_quality(mu_mse, data["target"], splits),
                    "dfl_deterministic": forecast_quality(
                        mu_det, data["target"], splits
                    ),
                    "dfl_adaptive": forecast_quality(mu_ad, data["target"], splits),
                },
                "seconds": time.time() - t_seed,
            }
        )
        if verbose:
            print(
                f"  seed {seed} done in {time.time() - t_seed:.1f}s: det best_epoch={det_info['best_epoch']} "
                f"adaptive best_epoch={ad_info['best_epoch']} factor_cov={factor_cov['coverage']:.3f}",
                flush=True,
            )

    # Aggregate tables.
    perf_long = pd.DataFrame(perf_rows)
    perf_summary = seed_summary(perf_long)
    perf_long.to_csv(output_dir / "performance_by_seed.csv", index=False)
    perf_summary.to_csv(output_dir / "performance_summary.csv", index=False)

    avg_net: dict[str, np.ndarray] = {}
    avg_gross: dict[str, np.ndarray] = {}
    avg_turn: dict[str, np.ndarray] = {}
    avg_rows = []
    for s in V2_STRATEGIES:
        nets = np.vstack([net_by_seed[s][seed] for seed in seeds])
        grosses = np.vstack([gross_by_seed[s][seed] for seed in seeds])
        turns = np.vstack([turn_by_seed[s][seed] for seed in seeds])
        avg_net[s] = nets.mean(axis=0)
        avg_gross[s] = grosses.mean(axis=0)
        avg_turn[s] = turns.mean(axis=0)
        st = performance_stats(avg_net[s], rf_test, 0.5 * avg_turn[s])
        st["strategy"] = s
        avg_rows.append({"strategy": s, **st})
    avg_perf = pd.DataFrame(avg_rows)
    avg_perf.to_csv(output_dir / "performance_seed_averaged.csv", index=False)

    monthly_long = pd.DataFrame(monthly_rows)
    monthly_long.to_csv(output_dir / "monthly_returns_by_seed.csv", index=False)
    monthly_wide = pd.DataFrame(
        {"date": [str(pd.Timestamp(d).date()) for d in test_dates]}
    )
    for s in V2_STRATEGIES:
        monthly_wide[s] = avg_net[s]
    monthly_wide.to_csv(output_dir / "monthly_returns_seed_averaged.csv", index=False)

    # Bootstrap contrasts + Holm.
    pairs = {
        "dfl_adaptive_vs_plugin": ("dfl_adaptive_calibrated", "mvo_plugin"),
        "dfl_deterministic_vs_plugin": ("dfl_deterministic", "mvo_plugin"),
        "ridge_plugin_vs_plugin": ("mvo_ridge_plugin", "mvo_plugin"),
        "dfl_adaptive_vs_ridge_plugin": ("dfl_adaptive_calibrated", "mvo_ridge_plugin"),
        "dfl_deterministic_vs_ridge_plugin": ("dfl_deterministic", "mvo_ridge_plugin"),
        "dfl_mondrian_vs_adaptive": (
            "dfl_adaptive_mondrian",
            "dfl_adaptive_calibrated",
        ),
        "dfl_adaptive_vs_equal_weight": ("dfl_adaptive_calibrated", "equal_weight"),
        "ridge_plugin_vs_equal_weight": ("mvo_ridge_plugin", "equal_weight"),
    }
    n_boot = 80 if v2cfg.quick else v2cfg.n_boot
    boot = {}
    for name, (a, b) in pairs.items():
        row = bootstrap_difference(
            avg_net[a], avg_net[b], rf_test, n_boot=n_boot, block=6, seed=expcfg.seed
        )
        row["p_raw"] = bootstrap_pvalue(row["delta_sharpe_prob_gt0"])
        boot[name] = row
    holm = holm_adjust({k: v["p_raw"] for k, v in boot.items()})
    for name, v in boot.items():
        v["p_holm"] = holm[name]["p_holm"]
        v["holm_significant_05"] = bool(holm[name]["p_holm"] < 0.05)
    pd.DataFrame(
        {
            "contrast": list(boot),
            **{
                k: [boot[c][k] for c in boot]
                for k in (
                    "delta_sharpe",
                    "delta_ann_excess_return_pct",
                    "p_raw",
                    "p_holm",
                    "holm_significant_05",
                )
            },
        }
    ).to_csv(output_dir / "bootstrap_holm.csv", index=False)

    # Cost sensitivity and subperiod robustness from seed-averaged gross returns.
    cost_rows = []
    for s in V2_STRATEGIES:
        grid = cost_sensitivity(avg_gross[s], avg_turn[s], rf_test, v2cfg.cost_bps)
        for label, row in grid.items():
            cost_rows.append({"strategy": s, "cost_label": label, **row})
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(output_dir / "cost_sensitivity.csv", index=False)

    sub_rows = []
    for s in V2_STRATEGIES:
        tab = subperiod_table(avg_net[s], rf_test, test_dates, 0.5 * avg_turn[s])
        for window, vals in tab.items():
            sub_rows.append({"strategy": s, "window": window, **vals})
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(output_dir / "subperiod_robustness.csv", index=False)

    np.savez_compressed(output_dir / "weights.npz", **weights_all)

    # JSON summary.
    results: dict[str, Any] = {
        "meta": {
            "schema": "calibrated-allocation-v2-development-v1",
            "profile": "v2-development",
            "label": "exploratory development suite on the same frozen panel/test path as v1; not confirmatory",
            "git_commit": __import__("subprocess")
            .run(
                ["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True
            )
            .stdout.strip(),
            "run_date": pd.Timestamp.now().isoformat(),
            "seeds": list(seeds),
            "n_test_months": int(len(test_dates)),
            "panel": panel_summary,
        },
        "config": _config_dict(expcfg, v2cfg),
        "ridge": ridge_info,
        "seed_records": seed_records,
        "calibration": calib_records,
        "bootstrap": boot,
        "holm": holm,
        "strategies": V2_STRATEGIES,
        "runtime_seconds": time.time() - started,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    (output_dir / "environment.json").write_text(
        json.dumps(
            __import__(
                "calibrated_allocation.provenance", fromlist=["environment_info"]
            ).environment_info(),
            indent=2,
        ),
        encoding="utf-8",
    )

    report_path = output_dir / "report.md"
    from .reporting import write_v2_report

    write_v2_report(
        output_dir,
        results,
        perf_long,
        perf_summary,
        avg_perf,
        boot,
        cost_df,
        sub_df,
        calib_records,
    )
    write_manifest(
        output_dir,
        root=C.ROOT,
        config=results["config"],
        input_paths=[
            C.DATA_PROCESSED / "panel.npz",
            C.DATA_PROCESSED / "panel_meta.json",
            C.DATA_RAW / "prices.csv",
        ],
        started_at=started,
        extra={
            "profile": "v2-development",
            "exploratory": True,
            "report": str(report_path.relative_to(output_dir)),
        },
    )
    return results
