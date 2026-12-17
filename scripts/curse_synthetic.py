"""Assumption-calibrated synthetic diagnostic of the optimizer's curse.

This is a supplement, not the headline empirical result. It uses the mean calibration
Ledoit-Wolf return covariance as the risk matrix and a Gaussian signal-plus-noise DGP:

    mu_true ~ N(0, rho * Sigma_ret)
    err     ~ N(0, (1-rho) * Sigma_ret)
    mu_hat  = mu_true + err       (so Cov(mu_hat) = Sigma_ret; reliability = rho)

We vary the forecast reliability rho over a grid spanning 0.1% to 5% cross-sectional R².
For each draw we solve oracle, plug-in, and shrunk plug-in MVO with the same constraints,
costs, and turnover cap as the main experiment. This measures how much of the plug-in's
claimed gain is illusory as a function of forecast reliability.
"""

from __future__ import annotations

import json

import numpy as np

from calibrated_allocation import config as C
from calibrated_allocation.data import load_dataset, split_indices
from calibrated_allocation.portfolio import equal_weight, solve_mvo


def main(n_sim: int = 100) -> None:
    expcfg = C.ExperimentConfig()
    pcfg = expcfg.portfolio
    data = load_dataset()
    splits = split_indices(data["dates"])
    cal = splits["calib"]
    N = len(data["universe"])
    Sigma_ret = np.mean(data["cov_lw"][cal], axis=0)
    Sigma_ret = 0.5 * (Sigma_ret + Sigma_ret.T)
    # Ensure PSD.
    vals, vecs = np.linalg.eigh(Sigma_ret)
    Sigma_ret = (vecs * np.maximum(vals, 1e-8)) @ vecs.T
    w_eq = equal_weight(N)
    rng = np.random.default_rng(expcfg.seed + 4242)
    lam_grid = np.array([0.0, 0.5, 0.75, 1.0, 1.25])
    rho_grid = [0.001, 0.005, 0.01, 0.025, 0.05]
    forecast_scale = 0.20
    Sigma_f = (forecast_scale**2) * Sigma_ret

    def utility(mu_true, w):
        turn = np.abs(w - w_eq).sum()
        return float(
            mu_true @ w - pcfg.cost_pct * turn - 0.5 * pcfg.gamma * (w @ Sigma_ret @ w)
        )

    out = {
        "meta": {
            "n_sim": n_sim,
            "seed": expcfg.seed + 4242,
            "label": "assumption-calibrated synthetic diagnostic; not an estimate of real-world effect",
            "dgp": "Sigma_f = 0.20^2 * Sigma_ret; mu_true ~ N(0, rho*Sigma_f); err ~ N(0,(1-rho)*Sigma_f); mu_hat = mu_true + err; all cross-sectionally demeaned",
            "forecast_scale": forecast_scale,
            "Sigma_ret_source": "mean Ledoit-Wolf calibration covariance",
            "lambda_grid": lam_grid.tolist(),
            "rho_grid": rho_grid,
        },
        "by_rho": {},
    }
    for rho in rho_grid:
        rows = []
        for i in range(n_sim):
            mu_true = rng.multivariate_normal(np.zeros(N), rho * Sigma_f)
            mu_true -= mu_true.mean()
            err = rng.multivariate_normal(np.zeros(N), (1.0 - rho) * Sigma_f)
            err -= err.mean()
            mu_hat = mu_true + err
            mu_hat -= mu_hat.mean()
            w_oracle = solve_mvo(mu_true, Sigma_ret, w_eq, pcfg)
            w_plugin = solve_mvo(mu_hat, Sigma_ret, w_eq, pcfg)
            claimed = float(mu_hat @ (w_plugin - w_eq))
            true = float(mu_true @ (w_plugin - w_eq))
            oracle_g = float(mu_true @ (w_oracle - w_eq))
            row = {
                "claimed_gain": claimed,
                "true_gain": true,
                "optimism_gap": claimed - true,
                "oracle_gain": oracle_g,
                "oracle_utility": utility(mu_true, w_oracle),
                "plugin_utility": utility(mu_true, w_plugin),
            }
            for lam in lam_grid:
                w_lam = solve_mvo(lam * mu_hat, Sigma_ret, w_eq, pcfg)
                row[f"utility_lam_{lam:.2f}"] = utility(mu_true, w_lam)
                row[f"gain_lam_{lam:.2f}"] = float(mu_true @ (w_lam - w_eq))
            rows.append(row)
        import pandas as pd

        df = pd.DataFrame(rows)
        util_cols = [f"utility_lam_{lam:.2f}" for lam in lam_grid]
        gain_cols = [f"gain_lam_{lam:.2f}" for lam in lam_grid]
        mean_util = df[util_cols].mean()
        mean_gain = df[gain_cols].mean()
        best_col = mean_util.idxmax()
        best_gain_col = mean_gain.idxmax()

        def ci(x):
            x = np.asarray(x)
            return [
                float(x.mean()),
                float(np.quantile(x, 0.025)),
                float(np.quantile(x, 0.975)),
            ]

        claimed = float(df["claimed_gain"].mean())
        true = float(df["true_gain"].mean())
        oracle_g = float(df["oracle_gain"].mean())
        out["by_rho"][f"{rho:.4f}"] = {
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
            "best_lambda_utility": float(best_col.replace("utility_lam_", "")),
            "best_lambda_gain": float(best_gain_col.replace("gain_lam_", "")),
            "utility_improvement_best_vs_lambda1": float(
                mean_util[best_col] - mean_util["utility_lam_1.00"]
            ),
            "true_gain_improvement_best_vs_lambda1": float(
                mean_gain[best_gain_col] - mean_gain["gain_lam_1.00"]
            ),
        }
        print(
            f"rho {rho:.4f}: claimed {claimed:.4f}%/mo, true {true:.4f}%/mo, optimism {claimed - true:.4f}%/mo, best_lam {out['by_rho'][f'{rho:.4f}']['best_lambda_utility']}",
            flush=True,
        )

    (C.ARTIFACTS / "curse_synthetic.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("Wrote artifacts/curse_synthetic.json")


if __name__ == "__main__":
    main()
