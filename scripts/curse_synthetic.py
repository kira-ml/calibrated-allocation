"""Assumption-calibrated synthetic diagnostic of the optimizer's curse.

This is a supplement, not the headline empirical result. It calibrates a one-period
Gaussian signal-plus-noise DGP to the calibration-window distribution of the MSE
forecasts and residuals, then measures how much of the plug-in MVO's claimed gain is
illusory and how much oracle-utility is lost.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from calibrated_allocation import config as C
from calibrated_allocation.data import load_dataset, split_indices
from calibrated_allocation.metrics import block_bootstrap_indices
from calibrated_allocation.models import ForecastNet, predict_mu
from calibrated_allocation.portfolio import equal_weight, solve_mvo


def _cov_psd(X: np.ndarray) -> np.ndarray:
    lw = LedoitWolf().fit(X)
    cov = np.asarray(lw.covariance_, dtype=float)
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-8)
    return (vecs * vals) @ vecs.T


def main(n_sim: int = 300) -> None:
    expcfg = C.ExperimentConfig()
    pcfg, mcfg = expcfg.portfolio, expcfg.model
    data = load_dataset()
    splits = split_indices(data["dates"])
    cal = splits["calib"]
    N = len(data["universe"])

    # Load the trained MSE forecaster and reconstruct calibration forecasts.
    model = ForecastNet(mcfg.feature_dim, mcfg.hidden, mcfg.hidden2, mcfg.dropout)
    model.load_state_dict(torch.load(C.ARTIFACTS / "model_mse.pt", map_location="cpu"))
    model.eval()
    mu_all = predict_mu(model, data["X"])
    mu_cal = mu_all[cal]
    resid_cal = data["target"][cal] - mu_cal

    Sigma_mu = _cov_psd(mu_cal)
    Sigma_eps = _cov_psd(resid_cal)
    Sigma_risk = np.mean(data["cov_lw"][cal], axis=0)
    Sigma_risk = 0.5 * (Sigma_risk + Sigma_risk.T)

    rng = np.random.default_rng(expcfg.seed + 4242)
    w_eq = equal_weight(N)
    lam_grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])

    def utility(mu_true, w):
        turn = np.abs(w - w_eq).sum()
        return float(
            mu_true @ w - pcfg.cost_pct * turn - 0.5 * pcfg.gamma * (w @ Sigma_risk @ w)
        )

    rows = []
    for i in range(n_sim):
        mu_true = rng.multivariate_normal(np.zeros(N), Sigma_mu)
        mu_true -= mu_true.mean()
        eps = rng.multivariate_normal(np.zeros(N), Sigma_eps)
        eps -= eps.mean()
        mu_hat = mu_true + eps

        w_oracle = solve_mvo(mu_true, Sigma_risk, w_eq, pcfg)
        w_plugin = solve_mvo(mu_hat, Sigma_risk, w_eq, pcfg)
        claimed_gain = float(mu_hat @ (w_plugin - w_eq))
        true_gain = float(mu_true @ (w_plugin - w_eq))
        oracle_gain = float(mu_true @ (w_oracle - w_eq))
        row = {
            "oracle_utility": utility(mu_true, w_oracle),
            "plugin_utility": utility(mu_true, w_plugin),
            "claimed_gain": claimed_gain,
            "true_gain": true_gain,
            "optimism_gap": claimed_gain - true_gain,
            "oracle_gain": oracle_gain,
            "sharpe_like_oracle": float(
                mu_true @ w_oracle / (np.sqrt(w_oracle @ Sigma_risk @ w_oracle) + 1e-12)
            ),
        }
        for lam in lam_grid:
            w_lam = solve_mvo(lam * mu_hat, Sigma_risk, w_eq, pcfg)
            row[f"utility_lam_{lam:.2f}"] = utility(mu_true, w_lam)
            row[f"gain_lam_{lam:.2f}"] = float(mu_true @ (w_lam - w_eq))
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"sim {i + 1}/{n_sim}", flush=True)

    import pandas as pd

    df = pd.DataFrame(rows)
    util_cols = [f"utility_lam_{lam:.2f}" for lam in lam_grid]
    mean_util = df[util_cols].mean()
    best_col = mean_util.idxmax()
    best_lam = float(best_col.replace("utility_lam_", ""))
    gain_cols = [f"gain_lam_{lam:.2f}" for lam in lam_grid]
    mean_gain = df[gain_cols].mean()
    best_gain_col = mean_gain.idxmax()
    best_gain_lam = float(best_gain_col.replace("gain_lam_", ""))

    def ci(x):
        x = np.asarray(x)
        return [
            float(x.mean()),
            float(np.quantile(x, 0.025)),
            float(np.quantile(x, 0.975)),
        ]

    claimed = df["claimed_gain"].mean()
    true = df["true_gain"].mean()
    oracle_g = df["oracle_gain"].mean()
    out = {
        "meta": {
            "n_sim": n_sim,
            "seed": expcfg.seed + 4242,
            "label": "assumption-calibrated synthetic diagnostic; not an estimate of real-world effect",
            "calibration": "Cov(mu_true) from Ledoit-Wolf fit to MSE forecasts on calibration months; Cov(eps) from Ledoit-Wolf fit to calibration residuals; risk covariance = mean calibration Ledoit-Wolf covariance",
            "Sigma_mu_trace": float(np.trace(Sigma_mu)),
            "Sigma_eps_trace": float(np.trace(Sigma_eps)),
            "implied_signal_share_trace": float(
                np.trace(Sigma_mu) / (np.trace(Sigma_mu) + np.trace(Sigma_eps))
            ),
            "lambda_grid": lam_grid.tolist(),
        },
        "claimed_gain_pct_month": ci(df["claimed_gain"]),
        "true_gain_pct_month": ci(df["true_gain"]),
        "optimism_gap_pct_month": ci(df["optimism_gap"]),
        "oracle_gain_pct_month": ci(df["oracle_gain"]),
        "share_claimed_gain_illusory": float((claimed - true) / claimed)
        if abs(claimed) > 1e-12
        else float("nan"),
        "curse_share_of_oracle_gain": float((oracle_g - true) / oracle_g)
        if abs(oracle_g) > 1e-12
        else float("nan"),
        "utility_oracle_mean": float(df["oracle_utility"].mean()),
        "utility_plugin_mean": float(df["plugin_utility"].mean()),
        "utility_regret_mean": float(
            (df["oracle_utility"] - df["plugin_utility"]).mean()
        ),
        "utility_by_lambda": {c: float(v) for c, v in mean_util.items()},
        "gain_by_lambda": {c: float(v) for c, v in mean_gain.items()},
        "best_lambda_utility": best_lam,
        "best_lambda_gain": best_gain_lam,
        "utility_improvement_best_vs_lambda1": float(
            mean_util[best_col] - mean_util["utility_lam_1.00"]
        ),
        "true_gain_improvement_best_vs_lambda1": float(
            mean_gain[best_gain_col] - mean_gain["gain_lam_1.00"]
        ),
    }
    (C.ARTIFACTS / "curse_synthetic.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
