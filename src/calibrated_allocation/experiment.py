"""End-to-end pre-registered experiment."""

from __future__ import annotations

import json
import math
import platform
import subprocess
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import config as C
from .baselines import (
    black_litterman_returns,
    hrp_weights,
    michaud_target_weights,
)
from .conformal import (
    calibrate_adaptive_radius,
    calibrate_fixed_radius,
    coverage_report,
    projected_scores,
)
from .covariance import (
    ambiguity_factor,
    matrix_inv_sqrt,
    matrix_sqrt,
    projected_ambiguity_shape,
)
from .data import ASSET_FEATURES, STATE_FEATURES, load_dataset, split_indices
from .metrics import (
    bootstrap_difference,
    drawdown_series_pct,
    one_sided_t_stat,
    performance_stats,
)
from .models import (
    predict_mu,
    predict_radius,
    train_dfl,
    train_mse,
)
from .portfolio import (
    drift_weights,
    equal_weight,
    one_way_turnover,
    portfolio_vol,
    solve_min_variance,
    solve_mvo,
    solve_tracking,
    turnover_l1,
)

STRATEGIES = [
    "equal_weight",
    "minvar_lw_linear",
    "minvar_lw_nonlinear",
    "minvar_rmt",
    "hrp",
    "herc",
    "black_litterman",
    "michaud",
    "mvo_plugin",
    "mvo_robust_full_fixed",
    "mvo_robust_factor_fixed",
    "dfl_deterministic",
    "dfl_adaptive_raw",
    "dfl_adaptive_calibrated",
]

FORECAST_STRATEGIES = [
    "black_litterman",
    "mvo_plugin",
    "mvo_robust_full_fixed",
    "mvo_robust_factor_fixed",
    "dfl_deterministic",
    "dfl_adaptive_raw",
    "dfl_adaptive_calibrated",
]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=C.ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def forecast_quality(mu: np.ndarray, target: np.ndarray, splits: dict) -> dict:
    """Pooled cross-sectional R2 and mean rank IC by split."""
    from scipy.stats import spearmanr

    out = {}
    for name, idx in splits.items():
        p = mu[idx].ravel()
        y = target[idx].ravel()
        sse = float(np.mean((y - p) ** 2))
        sst = float(np.mean(y**2))
        r2 = 1.0 - sse / sst if sst > 0 else float("nan")
        ics = []
        for i in idx:
            ic = spearmanr(mu[i], target[i]).statistic
            if np.isfinite(ic):
                ics.append(float(ic))
        ics = np.asarray(ics)
        out[name] = {
            "r2_zero_benchmark": float(r2),
            "mse": sse,
            "mean_rank_ic": float(ics.mean()) if len(ics) else float("nan"),
            "rank_ic_ir_ann": float(
                ics.mean() / (ics.std(ddof=1) + 1e-12) * np.sqrt(12.0)
            )
            if len(ics) > 1
            else float("nan"),
        }
    return out


def prepare_projections(data: dict, n_factors: int) -> dict:
    cov = data["cov_lw"]
    T, N, _ = cov.shape
    L_factor = np.zeros_like(cov)
    A_factor = np.zeros_like(cov)
    L_full = np.zeros_like(cov)
    A_full = np.zeros_like(cov)
    B_factor = np.zeros((T, int(n_factors), N))
    B_full = np.zeros_like(cov)
    for t in range(T):
        Lf, P = projected_ambiguity_shape(cov[t], n_factors)
        L_factor[t] = Lf
        A_factor[t] = P @ matrix_inv_sqrt(cov[t])
        L_full[t] = matrix_sqrt(cov[t])
        A_full[t] = matrix_inv_sqrt(cov[t])
        B_factor[t] = ambiguity_factor(cov[t], n_factors)
        B_full[t] = ambiguity_factor(cov[t], None)
    return {
        "L_factor": L_factor,
        "A_factor": A_factor,
        "L_full": L_full,
        "A_full": A_full,
        "B_factor": B_factor,
        "B_full": B_full,
    }


def train_models(
    data: dict, splits: dict, proj: dict, mcfg, pcfg, verbose: bool = True
) -> dict:
    tr = splits["train"]
    X_tr = data["X"][tr]
    y_tr = data["target"][tr]
    ret_tr = data["ret_next"][tr]
    cov_tr = data["cov_lw"][tr]
    state_z = data["state_z"]
    state_z_tr = state_z[tr]
    R_tr = proj["B_full"][tr]
    B_tr = proj["B_factor"][tr]
    A_tr = proj["A_factor"][tr]

    if verbose:
        print("Training MSE forecaster...", flush=True)
    t0 = time.time()
    mse_model, mse_hist, mse_info = train_mse(X_tr, y_tr, mcfg)
    mu_mse = predict_mu(mse_model, data["X"])
    print(
        f"  MSE done in {time.time() - t0:.1f}s, final loss {mse_hist[-1]:.4f}, "
        f"early-stop info {mse_info}",
        flush=True,
    )

    disp = np.log(np.clip(mu_mse.std(axis=1), 1e-6, None))
    disp_mean = float(disp[tr].mean())
    disp_std = float(disp[tr].std() + 1e-12)

    if verbose:
        print("Training DFL deterministic...", flush=True)
    t0 = time.time()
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
        verbose=verbose,
    )
    mu_det = predict_mu(det_model, data["X"])
    print(
        f"  DFL-det done in {time.time() - t0:.1f}s, final loss {det_hist[-1]:.4f}, "
        f"early-stop info {det_info}",
        flush=True,
    )

    if verbose:
        print("Training DFL adaptive...", flush=True)
    t0 = time.time()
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
        verbose=verbose,
    )
    mu_ad = predict_mu(ad_model, data["X"])
    raw_radius = predict_radius(scale_net, state_z, mu_ad, disp_mean, disp_std)
    print(
        f"  DFL-adaptive done in {time.time() - t0:.1f}s, final loss {ad_hist[-1]:.4f}, "
        f"early-stop info {ad_info}",
        flush=True,
    )

    return {
        "mse_model": mse_model,
        "mse_hist": mse_hist,
        "mse_info": mse_info,
        "det_model": det_model,
        "det_hist": det_hist,
        "det_info": det_info,
        "ad_model": ad_model,
        "scale_net": scale_net,
        "ad_hist": ad_hist,
        "ad_info": ad_info,
        "mu_mse": mu_mse,
        "mu_det": mu_det,
        "mu_ad": mu_ad,
        "raw_radius": raw_radius,
        "disp_mean": disp_mean,
        "disp_std": disp_std,
    }


def compute_conformal(data: dict, splits: dict, models: dict, mcfg, proj: dict) -> dict:
    cal, test = splits["calib"], splits["test"]
    K = mcfg.ambiguity_factors
    alpha = mcfg.coverage_alpha
    cov = data["cov_lw"]
    target = data["target"]
    mu_mse, mu_ad, raw_r = models["mu_mse"], models["mu_ad"], models["raw_radius"]

    fixed_full = calibrate_fixed_radius(mu_mse[cal], target[cal], cov[cal], None, alpha)
    fixed_factor = calibrate_fixed_radius(mu_mse[cal], target[cal], cov[cal], K, alpha)
    adaptive = calibrate_adaptive_radius(
        mu_ad[cal], raw_r[cal], target[cal], cov[cal], K, alpha
    )
    radius_adaptive = adaptive["quantile"] * raw_r

    test_dates = data["dates"][test]
    regimes = np.where(data["state_z"][test, 2] > 0.0, "high_vol", "low_vol")

    score_ad_factor = projected_scores(mu_ad[test], target[test], cov[test], K)
    score_ad_full = projected_scores(mu_ad[test], target[test], cov[test], None)
    score_mse_factor = projected_scores(mu_mse[test], target[test], cov[test], K)
    score_mse_full = projected_scores(mu_mse[test], target[test], cov[test], None)

    out = {
        "alpha": alpha,
        "n_factors": K,
        "ad_level": adaptive["level"],
        "fixed_full": {k: v for k, v in fixed_full.items() if k != "scores"},
        "fixed_factor": {k: v for k, v in fixed_factor.items() if k != "scores"},
        "adaptive": {
            k: v
            for k, v in adaptive.items()
            if k not in ("scores", "raw_radius", "ratios")
        },
        "calibration_diagnostics": {
            "adaptive_ratio_quantiles": np.quantile(
                adaptive["ratios"], [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
            ).tolist(),
            "raw_radius_mean_calib": float(raw_r[cal].mean()),
            "final_radius_mean_calib": float(radius_adaptive[cal].mean()),
            "final_radius_quantiles_calib": np.quantile(
                radius_adaptive[cal], [0.05, 0.5, 0.95]
            ).tolist(),
            "full_mahalanobis_mse_test_median": float(np.median(score_mse_full)),
            "factor_mahalanobis_mse_test_median": float(np.median(score_mse_factor)),
            "full_mahalanobis_ad_test_median": float(np.median(score_ad_full)),
            "factor_mahalanobis_ad_test_median": float(np.median(score_ad_factor)),
        },
        "coverage": {
            "dfl_adaptive_factor": coverage_report(
                score_ad_factor, radius_adaptive[test], test_dates, regimes
            ),
            "dfl_adaptive_full_score_under_factor_radius": coverage_report(
                score_ad_full, radius_adaptive[test], test_dates, regimes
            ),
            "mvo_plugin_fixed_factor": coverage_report(
                score_mse_factor,
                np.full(len(test), fixed_factor["radius"]),
                test_dates,
                regimes,
            ),
            "mvo_plugin_fixed_full": coverage_report(
                score_mse_full,
                np.full(len(test), fixed_full["radius"]),
                test_dates,
                regimes,
            ),
        },
        "radius_adaptive": radius_adaptive,
        "test_scores_ad_factor": score_ad_factor,
        "test_scores_ad_full": score_ad_full,
        "regimes_test": regimes,
    }
    return out


def _strategy_weight(
    name: str,
    t: int,
    data: dict,
    w_prev: np.ndarray,
    pcfg: C.PortfolioConfig,
    mcfg: C.ModelConfig,
    models: dict,
    conf: dict,
    proj: dict,
    michaud_targets: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    N = len(w_prev)
    cov = data["cov_lw"][t]
    w_eq = equal_weight(N)
    mu = None
    mu_view = None
    if name == "equal_weight":
        w = solve_tracking(w_eq, w_prev, pcfg)
    elif name == "minvar_lw_linear":
        w = solve_min_variance(cov, w_prev, pcfg)
    elif name == "minvar_lw_nonlinear":
        w = solve_min_variance(data["cov_nl"][t], w_prev, pcfg)
    elif name == "minvar_rmt":
        w = solve_min_variance(data["cov_rmt"][t], w_prev, pcfg)
    elif name == "hrp":
        w = solve_tracking(hrp_weights(cov, "hrp"), w_prev, pcfg)
    elif name == "herc":
        w = solve_tracking(hrp_weights(cov, "herc"), w_prev, pcfg)
    elif name == "black_litterman":
        mu_view = models["mu_mse"][t]
        mu = black_litterman_returns(mu_view, cov, pcfg.gamma, w_eq, tau=0.25)
        w = solve_mvo(mu, cov, w_prev, pcfg)
    elif name == "michaud":
        w = solve_tracking(michaud_targets[t], w_prev, pcfg)
    elif name == "mvo_plugin":
        mu = models["mu_mse"][t]
        w = solve_mvo(mu, cov, w_prev, pcfg)
    elif name == "mvo_robust_full_fixed":
        mu = models["mu_mse"][t]
        w = solve_mvo(
            mu,
            cov,
            w_prev,
            pcfg,
            robust_radius=conf["fixed_full"]["radius"],
            L=proj["L_full"][t],
        )
    elif name == "mvo_robust_factor_fixed":
        mu = models["mu_mse"][t]
        w = solve_mvo(
            mu,
            cov,
            w_prev,
            pcfg,
            robust_radius=conf["fixed_factor"]["radius"],
            L=proj["L_factor"][t],
        )
    elif name == "dfl_deterministic":
        mu = models["mu_det"][t]
        w = solve_mvo(mu, cov, w_prev, pcfg)
    elif name == "dfl_adaptive_raw":
        mu = models["mu_ad"][t]
        w = solve_mvo(
            mu,
            cov,
            w_prev,
            pcfg,
            robust_radius=float(models["raw_radius"][t]),
            L=proj["L_factor"][t],
        )
    elif name == "dfl_adaptive_calibrated":
        mu = models["mu_ad"][t]
        w = solve_mvo(
            mu,
            cov,
            w_prev,
            pcfg,
            robust_radius=float(conf["radius_adaptive"][t]),
            L=proj["L_factor"][t],
        )
    else:
        raise KeyError(name)
    return w, mu, (mu_view if mu_view is not None else mu)


def _oracle_objective(
    w: np.ndarray,
    w_prev: np.ndarray,
    r: np.ndarray,
    cov: np.ndarray,
    pcfg: C.PortfolioConfig,
) -> float:
    turn = turnover_l1(w, w_prev)
    return float(w @ r - pcfg.cost_pct * turn - 0.5 * pcfg.gamma * (w @ cov @ w))


def run_backtest(
    data: dict,
    splits: dict,
    models: dict,
    conf: dict,
    proj: dict,
    pcfg: C.PortfolioConfig,
    mcfg: C.ModelConfig,
    expcfg: C.ExperimentConfig,
    verbose: bool = True,
) -> dict:
    dates = data["dates"]
    bt_idx = np.where((dates >= C.WARMUP_START) & (dates <= C.TEST_END))[0]
    test_set = set(splits["test"].tolist())
    test_positions = np.array([j for j, t in enumerate(bt_idx) if int(t) in test_set])
    test_global = bt_idx[test_positions]
    N = len(data["universe"])
    w_eq = equal_weight(N)

    if verbose:
        print("Precomputing Michaud resampled targets...", flush=True)
    t0 = time.time()
    michaud_targets: dict[int, np.ndarray] = {}
    for t in bt_idx:
        rng = np.random.default_rng(expcfg.seed + int(t))
        michaud_targets[int(t)] = michaud_target_weights(
            data["monthly_hist"][int(t)], pcfg, n_resamples=expcfg.n_bootstrap, rng=rng
        )
    if verbose:
        print(f"  Michaud targets done in {time.time() - t0:.1f}s", flush=True)

    weights: dict[str, np.ndarray] = {s: np.zeros((len(bt_idx), N)) for s in STRATEGIES}
    prev_weights: dict[str, np.ndarray] = {
        s: np.zeros((len(bt_idx), N)) for s in STRATEGIES
    }
    mu_used: dict[str, np.ndarray] = {
        s: np.zeros((len(bt_idx), N)) for s in FORECAST_STRATEGIES
    }
    mu_view_used: dict[str, np.ndarray] = {
        s: np.zeros((len(bt_idx), N)) for s in FORECAST_STRATEGIES
    }
    w_prev = {s: w_eq.copy() for s in STRATEGIES}
    oracle_w = np.zeros((len(bt_idx), N))
    oracle_prev_pre = np.zeros((len(bt_idx), N))
    oracle_prev = w_eq.copy()

    if verbose:
        print("Running strategy backtests...", flush=True)
    t0 = time.time()
    for j, t in enumerate(bt_idx):
        t = int(t)
        for s in STRATEGIES:
            prev_weights[s][j] = w_prev[s]
            w, mu, mu_view = _strategy_weight(
                s, t, data, w_prev[s], pcfg, mcfg, models, conf, proj, michaud_targets
            )
            weights[s][j] = w
            if s in FORECAST_STRATEGIES:
                mu_used[s][j] = mu if mu is not None else models["mu_mse"][t]
                mu_view_used[s][j] = (
                    mu_view if mu_view is not None else models["mu_mse"][t]
                )
            # Pre-trade weights at the next rebalance drift with the month's returns.
            w_prev[s] = drift_weights(w, data["ret_next"][t])
        oracle_prev_pre[j] = oracle_prev
        oracle_w[j] = solve_mvo(
            data["ret_next"][t], data["cov_lw"][t], oracle_prev, pcfg
        )
        oracle_prev = drift_weights(oracle_w[j], data["ret_next"][t])
    if verbose:
        print(f"  Backtests done in {time.time() - t0:.1f}s", flush=True)

    # Performance and monthly series.
    perf: dict[str, dict] = {}
    series: dict[str, dict[str, np.ndarray]] = {}
    diag_rows = []
    for s in STRATEGIES:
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
        perf[s] = performance_stats(
            net[test_positions], data["rf_next"][test_global], oneway[test_positions]
        )
        perf[s]["avg_turnover_l1"] = float(turn[test_positions].mean())
        perf[s]["avg_cost_pct_month"] = float(
            pcfg.cost_pct * turn[test_positions].mean()
        )
        perf[s]["ann_cost_drag_pct"] = float(
            pcfg.cost_pct * turn[test_positions].mean() * 12.0
        )
        perf[s]["avg_risk_penalty_pct"] = float(risk[test_positions].mean())
        perf[s]["avg_effective_n"] = float(
            np.mean(
                1.0 / np.clip(np.sum(w_all[test_positions] ** 2, axis=1), 1e-12, None)
            )
        )
        series[s] = {
            "net_return_pct": net[test_positions],
            "gross_return_pct": gross[test_positions],
            "excess_return_pct": net[test_positions] - data["rf_next"][test_global],
            "turnover_l1": turn[test_positions],
            "one_way_turnover": oneway[test_positions],
            "risk_penalty_pct": risk[test_positions],
        }
        for jj, tj in enumerate(test_positions):
            diag_rows.append(
                {
                    "date": str(dates[bt_idx[tj]].date()),
                    "strategy": s,
                    "net_return_pct": float(net[tj]),
                    "gross_return_pct": float(gross[tj]),
                    "turnover_l1": float(turn[tj]),
                    "one_way_turnover": float(oneway[tj]),
                    "risk_penalty_pct": float(risk[tj]),
                }
            )

    # Global oracle.
    ow = oracle_w
    op = oracle_prev_pre
    oturn = np.abs(ow - op).sum(axis=1)
    onet = np.sum(ow * data["ret_next"][bt_idx], axis=1) - pcfg.cost_pct * oturn
    perf["oracle_mu"] = performance_stats(
        onet[test_positions], data["rf_next"][test_global], 0.5 * oturn[test_positions]
    )
    series["oracle_mu"] = {
        "net_return_pct": onet[test_positions],
        "gross_return_pct": np.sum(ow * data["ret_next"][bt_idx], axis=1)[
            test_positions
        ],
        "excess_return_pct": onet[test_positions] - data["rf_next"][test_global],
        "turnover_l1": oturn[test_positions],
        "one_way_turnover": 0.5 * oturn[test_positions],
        "risk_penalty_pct": 0.5
        * pcfg.gamma
        * np.einsum("ti,tij,tj->t", ow, data["cov_lw"][bt_idx], ow)[test_positions],
    }

    # Forecast-realized optimism gap and oracle regret per strategy.
    optimism: dict[str, dict] = {}
    regret: dict[str, dict] = {}
    if verbose:
        print("Computing optimism gap and per-strategy oracle regret...", flush=True)
    t0 = time.time()
    for s in STRATEGIES:
        if s in FORECAST_STRATEGIES:
            pred = np.array(
                [mu_used[s][jj] @ (weights[s][jj] - w_eq) for jj in range(len(bt_idx))]
            )[test_positions]
            real = np.array(
                [
                    data["ret_next"][int(bt_idx[jj])] @ (weights[s][jj] - w_eq)
                    for jj in range(len(bt_idx))
                ]
            )[test_positions]
            opt = pred - real
            optimism[s] = {
                "predicted_gain_ann_pct": float(pred.mean() * 12.0),
                "realized_gain_ann_pct": float(real.mean() * 12.0),
                "optimism_gap_ann_pct": float(opt.mean() * 12.0),
                "optimism_gap_t": one_sided_t_stat(opt),
                "realized_to_predicted_ratio": float(real.sum() / pred.sum())
                if abs(pred.sum()) > 1e-9
                else float("nan"),
                "share_predicted_unrealized": float(1.0 - real.sum() / pred.sum())
                if abs(pred.sum()) > 1e-9
                else float("nan"),
            }
        reg = np.empty(len(test_positions))
        for jj, tj in enumerate(test_positions):
            t = int(bt_idx[tj])
            w = weights[s][tj]
            wp = prev_weights[s][tj]
            ow_cond = solve_mvo(data["ret_next"][t], data["cov_lw"][t], wp, pcfg)
            j_or = _oracle_objective(
                ow_cond, wp, data["ret_next"][t], data["cov_lw"][t], pcfg
            )
            j_w = _oracle_objective(w, wp, data["ret_next"][t], data["cov_lw"][t], pcfg)
            reg[jj] = j_or - j_w
        regret[s] = {
            "mean_regret_pct_month": float(reg.mean()),
            "ann_regret_pct": float(reg.mean() * 12.0),
            "median_regret_pct_month": float(np.median(reg)),
            "p90_regret_pct_month": float(np.quantile(reg, 0.9)),
            "worst_regret_pct_month": float(reg.max()),
            "oracle_share_of_capital": float(
                perf[s]["sharpe"] / perf["oracle_mu"]["sharpe"]
            )
            if perf["oracle_mu"]["sharpe"]
            else float("nan"),
        }
    if verbose:
        print(f"  Regret done in {time.time() - t0:.1f}s", flush=True)

    # Weight instability under forecast perturbation.
    resid = data["target"][splits["calib"]] - models["mu_mse"][splits["calib"]]
    rmse = float(np.sqrt(np.mean(resid**2)))
    sigma_pert = expcfg.perturbation_scale * rmse
    instability: dict[str, dict] = {}
    if verbose:
        print(
            f"Computing weight instability (perturb sigma={sigma_pert:.3f} pct, {expcfg.n_perturb} draws)...",
            flush=True,
        )
    t0 = time.time()
    for s in FORECAST_STRATEGIES:
        rng = np.random.default_rng(expcfg.seed + 999 + FORECAST_STRATEGIES.index(s))
        noise_l1, signal_l1 = [], []
        for jj, tj in enumerate(test_positions):
            t = int(bt_idx[tj])
            w0 = weights[s][tj]
            wp = prev_weights[s][tj]
            cov = data["cov_lw"][t]
            mu0 = mu_view_used[s][jj]
            # noise perturbations
            vals = []
            for _ in range(expcfg.n_perturb):
                d = rng.normal(0.0, sigma_pert, size=N)
                mu_p = mu0 + d
                if s == "black_litterman":
                    mu_p_use = black_litterman_returns(
                        mu_p, cov, pcfg.gamma, w_eq, tau=0.25
                    )
                    w_p = solve_mvo(mu_p_use, cov, wp, pcfg)
                elif s in ("mvo_plugin", "dfl_deterministic"):
                    w_p = solve_mvo(mu_p, cov, wp, pcfg)
                elif s == "mvo_robust_full_fixed":
                    w_p = solve_mvo(
                        mu_p,
                        cov,
                        wp,
                        pcfg,
                        robust_radius=conf["fixed_full"]["radius"],
                        L=proj["L_full"][t],
                    )
                elif s == "mvo_robust_factor_fixed":
                    w_p = solve_mvo(
                        mu_p,
                        cov,
                        wp,
                        pcfg,
                        robust_radius=conf["fixed_factor"]["radius"],
                        L=proj["L_factor"][t],
                    )
                elif s == "dfl_adaptive_raw":
                    w_p = solve_mvo(
                        mu_p,
                        cov,
                        wp,
                        pcfg,
                        robust_radius=float(models["raw_radius"][t]),
                        L=proj["L_factor"][t],
                    )
                elif s == "dfl_adaptive_calibrated":
                    w_p = solve_mvo(
                        mu_p,
                        cov,
                        wp,
                        pcfg,
                        robust_radius=float(conf["radius_adaptive"][t]),
                        L=proj["L_factor"][t],
                    )
                else:
                    raise KeyError(s)
                vals.append(one_way_turnover(w_p, w0))
            noise_l1.append(float(np.mean(vals)))
            # signal perturbation: scale forecast dispersion by +5%
            mu_sig = mu0 * 1.05
            if s == "black_litterman":
                mu_sig_use = black_litterman_returns(
                    mu_sig, cov, pcfg.gamma, w_eq, tau=0.25
                )
                w_s = solve_mvo(mu_sig_use, cov, wp, pcfg)
            elif s in ("mvo_plugin", "dfl_deterministic"):
                w_s = solve_mvo(mu_sig, cov, wp, pcfg)
            elif s == "mvo_robust_full_fixed":
                w_s = solve_mvo(
                    mu_sig,
                    cov,
                    wp,
                    pcfg,
                    robust_radius=conf["fixed_full"]["radius"],
                    L=proj["L_full"][t],
                )
            elif s == "mvo_robust_factor_fixed":
                w_s = solve_mvo(
                    mu_sig,
                    cov,
                    wp,
                    pcfg,
                    robust_radius=conf["fixed_factor"]["radius"],
                    L=proj["L_factor"][t],
                )
            elif s == "dfl_adaptive_raw":
                w_s = solve_mvo(
                    mu_sig,
                    cov,
                    wp,
                    pcfg,
                    robust_radius=float(models["raw_radius"][t]),
                    L=proj["L_factor"][t],
                )
            elif s == "dfl_adaptive_calibrated":
                w_s = solve_mvo(
                    mu_sig,
                    cov,
                    wp,
                    pcfg,
                    robust_radius=float(conf["radius_adaptive"][t]),
                    L=proj["L_factor"][t],
                )
            signal_l1.append(one_way_turnover(w_s, w0))
        instability[s] = {
            "noise_one_way_instability": float(np.mean(noise_l1)),
            "noise_one_way_instability_median": float(np.median(noise_l1)),
            "signal_5pct_one_way_sensitivity": float(np.mean(signal_l1)),
            "noise_to_signal_ratio": float(
                np.mean(noise_l1) / (np.mean(signal_l1) + 1e-12)
            ),
            "rmse_calibration_pct": rmse,
            "perturb_sigma_pct": sigma_pert,
            "n_perturb_per_month": expcfg.n_perturb,
        }
    if verbose:
        print(f"  Instability done in {time.time() - t0:.1f}s", flush=True)

    # Paired bootstrap comparisons.
    comparisons = {
        "dfl_adaptive_vs_plugin": ("dfl_adaptive_calibrated", "mvo_plugin"),
        "dfl_deterministic_vs_plugin": ("dfl_deterministic", "mvo_plugin"),
        "dfl_adaptive_vs_deterministic": (
            "dfl_adaptive_calibrated",
            "dfl_deterministic",
        ),
        "dfl_adaptive_vs_minvar_lw": ("dfl_adaptive_calibrated", "minvar_lw_linear"),
        "dfl_adaptive_vs_hrp": ("dfl_adaptive_calibrated", "hrp"),
        "dfl_adaptive_vs_black_litterman": (
            "dfl_adaptive_calibrated",
            "black_litterman",
        ),
        "dfl_adaptive_vs_equal_weight": ("dfl_adaptive_calibrated", "equal_weight"),
        "plugin_vs_equal_weight": ("mvo_plugin", "equal_weight"),
        "robust_full_vs_plugin": ("mvo_robust_full_fixed", "mvo_plugin"),
        "robust_factor_vs_plugin": ("mvo_robust_factor_fixed", "mvo_plugin"),
        "dfl_adaptive_vs_robust_factor": (
            "dfl_adaptive_calibrated",
            "mvo_robust_factor_fixed",
        ),
    }
    boot = {}
    for name, (a, b) in comparisons.items():
        boot[name] = bootstrap_difference(
            series[a]["net_return_pct"],
            series[b]["net_return_pct"],
            data["rf_next"][test_global],
            n_boot=2000,
            block=6,
            seed=expcfg.seed,
        )

    weights_out = {
        "bt_dates": np.array([str(dates[t].date()) for t in bt_idx]),
        "test_positions": test_positions,
        **{f"w_{s}": weights[s] for s in STRATEGIES},
        **{f"prev_{s}": prev_weights[s] for s in STRATEGIES},
    }
    return {
        "perf": perf,
        "series": series,
        "optimism": optimism,
        "regret": regret,
        "instability": instability,
        "bootstrap": boot,
        "weights": weights_out,
        "diag_rows": diag_rows,
        "test_global": test_global,
        "bt_idx": bt_idx,
        "test_positions": test_positions,
        "sigma_pert": sigma_pert,
    }


def make_plots(results: dict, backtest: dict, data: dict, conf: dict) -> None:
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    dates = data["dates"][backtest["test_global"]]
    series = backtest["series"]
    key = [
        ("equal_weight", "1/N"),
        ("minvar_lw_linear", "MinVar LW"),
        ("hrp", "HRP"),
        ("black_litterman", "Black-Litterman"),
        ("mvo_plugin", "Plug-in MVO"),
        ("dfl_deterministic", "DFL deterministic"),
        ("dfl_adaptive_calibrated", "DFL adaptive (conformal)"),
        ("oracle_mu", "Oracle-mu (look-ahead)"),
    ]
    plt.figure(figsize=(11, 6))
    for s, label in key:
        r = series[s]["net_return_pct"]
        nav = np.cumprod(1.0 + r / 100.0)
        ls = "--" if s == "oracle_mu" else "-"
        plt.plot(
            dates,
            nav,
            label=label,
            linestyle=ls,
            linewidth=1.8 if s.startswith("dfl") else 1.2,
        )
    plt.yscale("log")
    plt.title("Out-of-sample net cumulative growth (2019-01 to 2026-10)")
    plt.ylabel("Growth of $1 (log scale)")
    plt.legend(fontsize=8, ncol=2)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(C.ARTIFACTS / "cumulative_returns.png", dpi=160)
    plt.close()

    plt.figure(figsize=(11, 5))
    for s, label in key:
        r = series[s]["net_return_pct"]
        dd = drawdown_series_pct(r)
        ls = "--" if s == "oracle_mu" else "-"
        plt.plot(
            dates,
            dd,
            label=label,
            linestyle=ls,
            linewidth=1.4 if s.startswith("dfl") else 1.0,
        )
    plt.title("Out-of-sample net drawdowns")
    plt.ylabel("Drawdown (%)")
    plt.legend(fontsize=8, ncol=2)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(C.ARTIFACTS / "drawdowns.png", dpi=160)
    plt.close()

    plt.figure(figsize=(11, 5))
    names = [s for s in FORECAST_STRATEGIES if s in backtest["instability"]]
    x = np.arange(len(names))
    vals = [backtest["instability"][s]["noise_one_way_instability"] for s in names]
    sig = [backtest["instability"][s]["signal_5pct_one_way_sensitivity"] for s in names]
    plt.bar(x - 0.2, vals, width=0.4, label="noise perturbation")
    plt.bar(x + 0.2, sig, width=0.4, label="+5% signal scale")
    plt.xticks(x, [s.replace("_", "\n") for s in names], fontsize=7)
    plt.ylabel("One-way weight change")
    plt.title("Weight sensitivity to forecast noise vs signal")
    plt.legend()
    plt.tight_layout()
    plt.savefig(C.ARTIFACTS / "weight_sensitivity.png", dpi=160)
    plt.close()

    # Conformal coverage by year and rolling.
    cov = conf["coverage"]
    rep = cov["dfl_adaptive_factor"]
    years = sorted(rep["by_year"].keys())
    covs = [rep["by_year"][y]["coverage"] for y in years]
    plt.figure(figsize=(10, 4))
    plt.plot(years, covs, marker="o", label="DFL-adaptive factor coverage")
    plt.axhline(1 - conf["alpha"], color="black", linestyle="--", label="nominal 90%")
    plt.ylim(0, 1.05)
    plt.title("Conformal coverage by test year (projected factor ellipsoid)")
    plt.ylabel("Empirical coverage")
    plt.legend()
    plt.tight_layout()
    plt.savefig(C.ARTIFACTS / "conformal_coverage.png", dpi=160)
    plt.close()


def run_experiment(verbose: bool = True) -> dict:
    # Small dense solves: single-threaded execution avoids BLAS/torch thread thrash.
    torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:  # noqa: BLE001
        pass
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    expcfg = C.ExperimentConfig()
    pcfg, mcfg = expcfg.portfolio, expcfg.model
    data = load_dataset()
    splits = split_indices(data["dates"])
    if verbose:
        print(
            f"Panel {data['X'].shape}, splits: "
            + ", ".join(f"{k}={len(v)}" for k, v in splits.items()),
            flush=True,
        )

    proj = prepare_projections(data, mcfg.ambiguity_factors)
    models = train_models(data, splits, proj, mcfg, pcfg, verbose=verbose)
    conf = compute_conformal(data, splits, models, mcfg, proj)
    backtest = run_backtest(
        data, splits, models, conf, proj, pcfg, mcfg, expcfg, verbose=verbose
    )

    results = {
        "meta": {
            "git_commit": git_commit(),
            "run_date": pd.Timestamp.today().isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "seed": expcfg.seed,
            "splits": {
                k: {
                    "n": int(len(v)),
                    "start": str(data["dates"][v[0]].date()),
                    "end": str(data["dates"][v[-1]].date()),
                }
                for k, v in splits.items()
            },
            "test_months": int(len(splits["test"])),
            "n_assets": int(len(data["universe"])),
            "universe": data["universe"],
            "asset_features": ASSET_FEATURES,
            "state_features": STATE_FEATURES,
            "portfolio_config": pcfg.__dict__,
            "model_config": mcfg.__dict__,
            "experiment_config": {
                "n_bootstrap": expcfg.n_bootstrap,
                "n_perturb": expcfg.n_perturb,
                "perturbation_scale": expcfg.perturbation_scale,
                "seed": expcfg.seed,
            },
        },
        "training": {
            "mse_final": models["mse_hist"][-1],
            "mse_first": models["mse_hist"][0],
            "mse_early_stopping": models["mse_info"],
            "dfl_det_early_stopping": models["det_info"],
            "dfl_ad_early_stopping": models["ad_info"],
            "dfl_det_final": models["det_hist"][-1],
            "dfl_det_first": models["det_hist"][0],
            "dfl_ad_final": models["ad_hist"][-1],
            "dfl_ad_first": models["ad_hist"][0],
            "disp_mean": models["disp_mean"],
            "disp_std": models["disp_std"],
        },
        "forecast_quality": {
            "mse": forecast_quality(models["mu_mse"], data["target"], splits),
            "dfl_deterministic": forecast_quality(
                models["mu_det"], data["target"], splits
            ),
            "dfl_adaptive": forecast_quality(models["mu_ad"], data["target"], splits),
        },
        "conformal": {k: v for k, v in conf.items() if not isinstance(v, np.ndarray)},
        "performance": backtest["perf"],
        "optimism": backtest["optimism"],
        "regret": backtest["regret"],
        "instability": backtest["instability"],
        "bootstrap": backtest["bootstrap"],
    }

    # Sanitize numpy scalars and non-finite floats for strict JSON.
    def _clean(obj):
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        if isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        if isinstance(obj, (float, np.floating)):
            v = float(obj)
            return v if math.isfinite(v) else None
        if isinstance(obj, (int, np.integer)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return _clean(obj.tolist())
        return obj

    results = _clean(results)
    (C.ARTIFACTS / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Tables and series.
    perf_rows = []
    for s, st in backtest["perf"].items():
        row = {"strategy": s}
        row.update(st)
        perf_rows.append(row)
    pd.DataFrame(perf_rows).to_csv(C.ARTIFACTS / "performance.csv", index=False)

    dates_test = data["dates"][backtest["test_global"]]
    ret_df = pd.DataFrame({"date": dates_test})
    for s in list(backtest["series"].keys()):
        ret_df[s] = backtest["series"][s]["net_return_pct"]
    ret_df.to_csv(C.ARTIFACTS / "monthly_net_returns.csv", index=False)

    pd.DataFrame(backtest["diag_rows"]).to_csv(
        C.ARTIFACTS / "monthly_diagnostics.csv", index=False
    )
    np.savez_compressed(C.ARTIFACTS / "weights.npz", **backtest["weights"])
    torch.save(models["mse_model"].state_dict(), C.ARTIFACTS / "model_mse.pt")
    torch.save(models["det_model"].state_dict(), C.ARTIFACTS / "model_dfl_det.pt")
    torch.save(models["ad_model"].state_dict(), C.ARTIFACTS / "model_dfl_adaptive.pt")
    torch.save(models["scale_net"].state_dict(), C.ARTIFACTS / "model_scale_net.pt")

    make_plots(results, backtest, data, conf)
    return results


if __name__ == "__main__":
    run_experiment(verbose=True)
