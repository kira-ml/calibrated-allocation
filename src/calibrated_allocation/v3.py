"""v0.3 research-grade development profile.

Adds a statistical factor risk model, shift-aware weighted and online ACI conformal
calibration, probabilistic/deflated Sharpe inference, and solver-hardening checks.
All runs on the v1 test path are exploratory/development, not fresh confirmation.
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
import torch

from . import config as C
from .conformal import (
    apply_mondrian_radius,
    calibrate_mondrian_adaptive_radius,
    calibrate_weighted_adaptive_radius,
    coverage_report,
    online_aci_radius,
)
from .covariance import effective_rank, factor_covariance
from .data import load_dataset, split_indices
from .diagnostics import (
    bootstrap_pvalue,
    cost_sensitivity,
    holm_adjust,
    seed_summary,
    subperiod_table,
)
from .experiment import compute_conformal, forecast_quality, prepare_projections
from .metrics import bootstrap_difference, deflated_sharpe_ratio, performance_stats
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
    solve_min_variance,
    solve_mvo,
)
from .provenance import environment_info, write_manifest
from .validation import strict_json_load, validate_panel
from .v2 import (
    V2_STRATEGIES,
    _json_default,
    _metrics_dict,
    _precompute_michaud,
)


@dataclass(frozen=True)
class V3Config:
    seeds: tuple[int, ...] = (20261217, 20261218, 20261219)
    scale_pretrain_epochs: int = 400
    scale_lr: float = 3e-3
    scale_weight_decay: float = 1e-2
    ridge_alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
    factor_k: int = 5
    weighted_half_life_months: float = 18.0
    aci_eta: float = 0.05
    aci_q_min: float = 0.1
    aci_q_max: float = 10.0
    n_boot: int = 2000
    cost_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 50.0)
    mondrian_min_regime_calib: int = 5
    quick: bool = False


V3_EXTRA_STRATEGIES = [
    "minvar_factor",
    "mvo_ridge_factor",
    "dfl_adaptive_weighted",
    "dfl_adaptive_aci",
]
V3_STRATEGIES = list(V2_STRATEGIES) + V3_EXTRA_STRATEGIES


def _config_dict(expcfg: C.ExperimentConfig, v3cfg: V3Config) -> dict[str, Any]:
    return {
        "profile": "v3-development",
        "portfolio": dataclasses.asdict(expcfg.portfolio),
        "model": dataclasses.asdict(expcfg.model),
        "experiment": dataclasses.asdict(expcfg),
        "v3": {**dataclasses.asdict(v3cfg), "seeds": list(v3cfg.seeds)},
    }


def _v3_backtest(
    data: dict,
    splits: dict,
    models: dict,
    conf: dict,
    proj: dict,
    pcfg: C.PortfolioConfig,
    mcfg: C.ModelConfig,
    mu_ridge: np.ndarray,
    factor_cov: np.ndarray,
    radius_mondrian: np.ndarray,
    radius_weighted: np.ndarray,
    radius_aci: np.ndarray,
    michaud_targets: dict[int, np.ndarray],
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
    weights = {s: np.zeros((len(bt_idx), N)) for s in V3_STRATEGIES}
    prev_weights = {s: np.zeros((len(bt_idx), N)) for s in V3_STRATEGIES}
    w_prev = {s: w_eq.copy() for s in V3_STRATEGIES}

    for j, t in enumerate(bt_idx):
        t = int(t)
        cov = data["cov_lw"][t]
        for s in V3_STRATEGIES:
            prev_weights[s][j] = w_prev[s]
            if s == "minvar_factor":
                w = solve_min_variance(factor_cov[t], w_prev[s], pcfg)
            elif s == "mvo_ridge_factor":
                w = solve_mvo(mu_ridge[t], factor_cov[t], w_prev[s], pcfg)
            elif s == "mvo_ridge_plugin":
                w = solve_mvo(mu_ridge[t], cov, w_prev[s], pcfg)
            elif s == "mvo_plugin":
                w = solve_mvo(models["mu_mse"][t], cov, w_prev[s], pcfg)
            elif s == "dfl_deterministic":
                w = solve_mvo(models["mu_det"][t], cov, w_prev[s], pcfg)
            elif s == "dfl_adaptive_mondrian":
                w = solve_mvo(
                    models["mu_ad"][t],
                    cov,
                    w_prev[s],
                    pcfg,
                    robust_radius=float(radius_mondrian[t]),
                    L=proj["L_factor"][t],
                )
            elif s == "dfl_adaptive_weighted":
                w = solve_mvo(
                    models["mu_ad"][t],
                    cov,
                    w_prev[s],
                    pcfg,
                    robust_radius=float(radius_weighted[t]),
                    L=proj["L_factor"][t],
                )
            elif s == "dfl_adaptive_aci":
                w = solve_mvo(
                    models["mu_ad"][t],
                    cov,
                    w_prev[s],
                    pcfg,
                    robust_radius=float(radius_aci[t]),
                    L=proj["L_factor"][t],
                )
            else:
                from .experiment import _strategy_weight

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
    for s in V3_STRATEGIES:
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
        }
    return perf, series, weights, prev_weights


def run_v3_experiment(
    output_dir: str | Path = "artifacts/v3",
    *,
    v3cfg: V3Config | None = None,
    expcfg: C.ExperimentConfig | None = None,
    verbose: bool = True,
) -> dict:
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
    v3cfg = v3cfg or V3Config()
    expcfg = expcfg or C.ExperimentConfig()
    pcfg, base_mcfg = expcfg.portfolio, expcfg.model

    data = load_dataset()
    panel_summary = validate_panel(data)
    if verbose:
        print(f"Panel validated: {panel_summary}", flush=True)
    splits = split_indices(data["dates"])
    proj = prepare_projections(data, base_mcfg.ambiguity_factors)
    factor_cov = np.asarray(
        [factor_covariance(c, v3cfg.factor_k) for c in data["cov_lw"]], dtype=float
    )
    eff_rank_mean = float(np.mean([effective_rank(c) for c in data["cov_lw"]]))
    eff_rank_factor = float(np.mean([effective_rank(c) for c in factor_cov]))
    if verbose:
        print(
            f"Factor covariance: k={v3cfg.factor_k}, mean effective rank = {eff_rank_mean:.2f} -> {eff_rank_factor:.2f}",
            flush=True,
        )

    tr = splits["train"]
    X_tr, y_tr = data["X"][tr], data["target"][tr]
    ret_tr, cov_tr = data["ret_next"][tr], data["cov_lw"][tr]
    R_tr, A_tr, B_tr = proj["B_full"][tr], proj["A_factor"][tr], proj["B_factor"][tr]
    state_z, state_z_tr = data["state_z"], data["state_z"][tr]
    regimes_all = np.where(state_z[:, 2] > 0.0, "high_vol", "low_vol")
    regimes_cal, regimes_test = (
        regimes_all[splits["calib"]],
        regimes_all[splits["test"]],
    )
    dates = data["dates"]
    bt_idx = np.where((dates >= C.WARMUP_START) & (dates <= C.TEST_END))[0]
    test_set = set(splits["test"].tolist())
    test_positions = np.array([j for j, t in enumerate(bt_idx) if int(t) in test_set])
    test_global = bt_idx[test_positions]
    test_dates = dates[test_global]
    rf_test = data["rf_next"][test_global]
    michaud_targets = _precompute_michaud(data, bt_idx, expcfg, pcfg, verbose)

    mu_ridge, ridge_info = fit_ridge_forecaster(
        X_tr,
        y_tr,
        data["X"],
        alphas=v3cfg.ridge_alphas,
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
    seed_records, calib_records = [], []
    net_by_seed = {s: {} for s in V3_STRATEGIES}
    gross_by_seed = {s: {} for s in V3_STRATEGIES}
    turn_by_seed = {s: {} for s in V3_STRATEGIES}
    seeds = (
        (int(v3cfg.seeds[0]),) if v3cfg.quick else tuple(int(s) for s in v3cfg.seeds)
    )
    for seed in seeds:
        t_seed = time.time()
        mcfg = dataclasses.replace(base_mcfg, seed=seed)
        if verbose:
            print(f"=== v3 seed {seed} ===", flush=True)
        mse_model, _, mse_info = train_mse(X_tr, y_tr, mcfg)
        mu_mse = predict_mu(mse_model, data["X"])
        disp = np.log(np.clip(mu_mse.std(axis=1), 1e-6, None))
        disp_mean, disp_std = float(disp[tr].mean()), float(disp[tr].std() + 1e-12)
        det_model, _, _, det_info = train_dfl(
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
            epochs=20 if v3cfg.quick else v3cfg.scale_pretrain_epochs,
            lr=v3cfg.scale_lr,
            weight_decay=v3cfg.scale_weight_decay,
            seed=seed + 101,
            verbose=False,
        )
        ad_model, scale_net, _, ad_info = train_dfl(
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

        # Existing v2 Mondrian variant.
        mon = calibrate_mondrian_adaptive_radius(
            mu_ad[splits["calib"]],
            raw_radius[splits["calib"]],
            data["target"][splits["calib"]],
            data["cov_lw"][splits["calib"]],
            regimes_cal,
            mcfg.ambiguity_factors,
            mcfg.coverage_alpha,
            v3cfg.mondrian_min_regime_calib,
        )
        radius_mondrian = apply_mondrian_radius(
            raw_radius, regimes_all, mon["q_by_regime"], mon["pooled_quantile"]
        )
        mon_cov = coverage_report(
            conf["test_scores_ad_factor"],
            radius_mondrian[splits["test"]],
            test_dates,
            regimes_test,
        )

        # v3 weighted conformal multiplier.
        weighted = calibrate_weighted_adaptive_radius(
            mu_ad[splits["calib"]],
            raw_radius[splits["calib"]],
            data["target"][splits["calib"]],
            data["cov_lw"][splits["calib"]],
            mcfg.ambiguity_factors,
            mcfg.coverage_alpha,
            v3cfg.weighted_half_life_months,
        )
        radius_weighted = weighted["quantile"] * np.clip(raw_radius, 1e-6, None)
        weighted_cov = coverage_report(
            conf["test_scores_ad_factor"],
            radius_weighted[splits["test"]],
            test_dates,
            regimes_test,
        )

        # v3 causal online ACI: warmup/other dates use initial split q; test path updated sequentially.
        q_init = float(conf["adaptive"]["quantile"])
        radius_aci = q_init * np.clip(raw_radius, 1e-6, None)
        aci = online_aci_radius(
            conf["test_scores_ad_factor"],
            radius_aci[splits["test"]],
            mcfg.coverage_alpha,
            q_init=q_init,
            eta=v3cfg.aci_eta,
            q_min=v3cfg.aci_q_min,
            q_max=v3cfg.aci_q_max,
        )
        radius_aci[splits["test"]] = aci["radii"]
        aci_cov = coverage_report(
            conf["test_scores_ad_factor"], aci["radii"], test_dates, regimes_test
        )

        perf, series, weights, prev_weights = _v3_backtest(
            data,
            splits,
            models,
            conf,
            proj,
            pcfg,
            mcfg,
            mu_ridge,
            factor_cov,
            radius_mondrian,
            radius_weighted,
            radius_aci,
            michaud_targets,
        )
        for s in V3_STRATEGIES:
            row = {"strategy": s, "seed": seed, **_metrics_dict(perf[s])}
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

        factor_cov_test = conf["coverage"]["dfl_adaptive_factor"]
        calib_records.append(
            {
                "seed": seed,
                "factor_coverage": factor_cov_test["coverage"],
                "factor_coverage_by_regime": factor_cov_test.get("by_regime", {}),
                "full_score_coverage": conf["coverage"][
                    "dfl_adaptive_full_score_under_factor_radius"
                ]["coverage"],
                "mondrian_coverage": mon_cov["coverage"],
                "mondrian_coverage_by_regime": mon_cov.get("by_regime", {}),
                "weighted_coverage": weighted_cov["coverage"],
                "weighted_coverage_by_regime": weighted_cov.get("by_regime", {}),
                "aci_coverage": float(aci["coverage"]),
                "aci_coverage_by_regime": aci_cov.get("by_regime", {}),
                "aci_q_init": q_init,
                "aci_q_final": aci["q_final"],
                "aci_eta": v3cfg.aci_eta,
                "weighted_quantile": weighted["quantile"],
                "weighted_half_life_months": v3cfg.weighted_half_life_months,
                "raw_radius_cv_test": float(
                    raw_radius[splits["test"]].std(ddof=0)
                    / max(raw_radius[splits["test"]].mean(), 1e-12)
                ),
                "final_radius_cv_test": float(
                    conf["radius_adaptive"][splits["test"]].std(ddof=0)
                    / max(conf["radius_adaptive"][splits["test"]].mean(), 1e-12)
                ),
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
                f"  seed {seed} done in {time.time() - t_seed:.1f}s: det={det_info['best_epoch']} ad={ad_info['best_epoch']} "
                f"cov pooled={factor_cov_test['coverage']:.3f} weighted={weighted_cov['coverage']:.3f} aci={aci['coverage']:.3f}",
                flush=True,
            )

    perf_long = pd.DataFrame(perf_rows)
    perf_summary = seed_summary(perf_long)
    perf_long.to_csv(output_dir / "performance_by_seed.csv", index=False)
    perf_summary.to_csv(output_dir / "performance_summary.csv", index=False)

    avg_net, avg_gross, avg_turn = {}, {}, {}
    avg_rows = []
    for s in V3_STRATEGIES:
        nets = np.vstack([net_by_seed[s][seed] for seed in seeds])
        gross = np.vstack([gross_by_seed[s][seed] for seed in seeds])
        turns = np.vstack([turn_by_seed[s][seed] for seed in seeds])
        avg_net[s], avg_gross[s], avg_turn[s] = (
            nets.mean(axis=0),
            gross.mean(axis=0),
            turns.mean(axis=0),
        )
        st = performance_stats(avg_net[s], rf_test, 0.5 * avg_turn[s])
        avg_rows.append({"strategy": s, **st})
    avg_perf = pd.DataFrame(avg_rows)
    avg_perf.to_csv(output_dir / "performance_seed_averaged.csv", index=False)
    pd.DataFrame(monthly_rows).to_csv(
        output_dir / "monthly_returns_by_seed.csv", index=False
    )
    wide = pd.DataFrame({"date": [str(pd.Timestamp(d).date()) for d in test_dates]})
    for s in V3_STRATEGIES:
        wide[s] = avg_net[s]
    wide.to_csv(output_dir / "monthly_returns_seed_averaged.csv", index=False)

    # Multiple-testing-aware Sharpe inference.
    trial_sharpes = avg_perf.set_index("strategy")["sharpe"].to_numpy(dtype=float)
    mt_rows = []
    for s in V3_STRATEGIES:
        excess = avg_net[s] - rf_test
        dsr = deflated_sharpe_ratio(excess, trial_sharpes)
        mt_rows.append(
            {
                "strategy": s,
                "psr": dsr["psr"],
                "dsr": dsr["dsr"],
                "sr0_annual": dsr["sr0_annual"],
                "trial_sr_variance": dsr["trial_sr_variance"],
                "n_trials": dsr["n_trials"],
            }
        )
    mt_df = pd.DataFrame(mt_rows)
    mt_df.to_csv(output_dir / "multiple_testing.csv", index=False)

    pairs = {
        "dfl_adaptive_vs_plugin": ("dfl_adaptive_calibrated", "mvo_plugin"),
        "dfl_deterministic_vs_plugin": ("dfl_deterministic", "mvo_plugin"),
        "ridge_plugin_vs_plugin": ("mvo_ridge_plugin", "mvo_plugin"),
        "ridge_factor_vs_ridge_plugin": ("mvo_ridge_factor", "mvo_ridge_plugin"),
        "minvar_factor_vs_minvar_lw": ("minvar_factor", "minvar_lw_linear"),
        "dfl_adaptive_vs_ridge_factor": ("dfl_adaptive_calibrated", "mvo_ridge_factor"),
        "dfl_weighted_vs_adaptive": (
            "dfl_adaptive_weighted",
            "dfl_adaptive_calibrated",
        ),
        "dfl_aci_vs_adaptive": ("dfl_adaptive_aci", "dfl_adaptive_calibrated"),
        "dfl_adaptive_vs_equal_weight": ("dfl_adaptive_calibrated", "equal_weight"),
        "ridge_plugin_vs_equal_weight": ("mvo_ridge_plugin", "equal_weight"),
    }
    n_boot = 80 if v3cfg.quick else v3cfg.n_boot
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

    cost_rows = []
    for s in V3_STRATEGIES:
        grid = cost_sensitivity(avg_gross[s], avg_turn[s], rf_test, v3cfg.cost_bps)
        for label, row in grid.items():
            cost_rows.append({"strategy": s, "cost_label": label, **row})
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(output_dir / "cost_sensitivity.csv", index=False)

    sub_rows = []
    for s in V3_STRATEGIES:
        tab = subperiod_table(avg_net[s], rf_test, test_dates, 0.5 * avg_turn[s])
        for window, vals in tab.items():
            sub_rows.append({"strategy": s, "window": window, **vals})
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(output_dir / "subperiod_robustness.csv", index=False)
    np.savez_compressed(output_dir / "weights.npz", **weights_all)

    results: dict[str, Any] = {
        "meta": {
            "schema": "calibrated-allocation-v3-development-v1",
            "profile": "v3-development",
            "label": "exploratory research-grade development suite on the same frozen panel/test path as v1; not confirmatory",
            "git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True
            ).stdout.strip(),
            "run_date": pd.Timestamp.now().isoformat(),
            "seeds": list(seeds),
            "n_test_months": int(len(test_dates)),
            "panel": panel_summary,
        },
        "config": _config_dict(expcfg, v3cfg),
        "ridge": ridge_info,
        "factor_risk": {
            "k": v3cfg.factor_k,
            "mean_effective_rank_original": eff_rank_mean,
            "mean_effective_rank_factor": eff_rank_factor,
        },
        "seed_records": seed_records,
        "calibration": calib_records,
        "multiple_testing": {
            row["strategy"]: {
                k: row[k]
                for k in ("psr", "dsr", "sr0_annual", "trial_sr_variance", "n_trials")
            }
            for row in mt_rows
        },
        "bootstrap": boot,
        "holm": holm,
        "strategies": V3_STRATEGIES,
        "runtime_seconds": time.time() - started,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, default=_json_default), encoding="utf-8"
    )
    (output_dir / "environment.json").write_text(
        json.dumps(environment_info(), indent=2), encoding="utf-8"
    )
    from .reporting import write_v3_report

    report_path = write_v3_report(
        output_dir,
        results,
        perf_summary,
        avg_perf,
        boot,
        cost_df,
        sub_df,
        calib_records,
        mt_df,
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
            "profile": "v3-development",
            "exploratory": True,
            "report": str(report_path.relative_to(output_dir)),
        },
    )
    return results
