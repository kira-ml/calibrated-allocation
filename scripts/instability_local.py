"""Post-hoc local weight-instability diagnostic at a smaller forecast perturbation.

The pre-registered run used perturbation sigma = 0.5 * calibration RMSE, which is large
relative to forecast dispersion. This script repeats the forecast-noise sensitivity for
key forecast-based strategies at 0.1 * RMSE and 0.25 * RMSE using the saved models and
weights, with no retraining.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from calibrated_allocation import config as C
from calibrated_allocation.baselines import black_litterman_returns
from calibrated_allocation.data import load_dataset, split_indices
from calibrated_allocation.experiment import prepare_projections
from calibrated_allocation.models import (
    ForecastNet,
    ScaleNet,
    predict_mu,
    predict_radius,
)
from calibrated_allocation.portfolio import equal_weight, one_way_turnover, solve_mvo


def main(n_draws: int = 10) -> None:
    expcfg = C.ExperimentConfig()
    pcfg, mcfg = expcfg.portfolio, expcfg.model
    data = load_dataset()
    splits = split_indices(data["dates"])
    test = splits["test"]
    cal = splits["calib"]
    N = len(data["universe"])
    w_eq = equal_weight(N)
    proj = prepare_projections(data, mcfg.ambiguity_factors)
    res = json.loads((C.ARTIFACTS / "results.json").read_text(encoding="utf-8"))
    q_adapt = res["conformal"]["adaptive"]["quantile"]
    r_factor = res["conformal"]["fixed_factor"]["radius"]
    r_full = res["conformal"]["fixed_full"]["radius"]

    def load_forecast(name, fname):
        m = ForecastNet(mcfg.feature_dim, mcfg.hidden, mcfg.hidden2, mcfg.dropout)
        m.load_state_dict(torch.load(C.ARTIFACTS / fname, map_location="cpu"))
        m.eval()
        return predict_mu(m, data["X"])

    mu_mse = load_forecast("mse", "model_mse.pt")
    mu_det = load_forecast("det", "model_dfl_det.pt")
    mu_ad = load_forecast("ad", "model_dfl_adaptive.pt")
    scale_net = ScaleNet(input_dim=data["state_z"].shape[1] + 1)
    scale_net.load_state_dict(
        torch.load(C.ARTIFACTS / "model_scale_net.pt", map_location="cpu")
    )
    scale_net.eval()
    disp = np.log(np.clip(mu_mse.std(axis=1), 1e-6, None))
    disp_mean = float(disp[splits["train"]].mean())
    disp_std = float(disp[splits["train"]].std() + 1e-12)
    raw_radius = predict_radius(scale_net, data["state_z"], mu_ad, disp_mean, disp_std)
    radius_adaptive = q_adapt * raw_radius

    resid = data["target"][cal] - mu_mse[cal]
    rmse = float(np.sqrt(np.mean(resid**2)))
    weights = np.load(C.ARTIFACTS / "weights.npz", allow_pickle=True)
    test_positions = weights["test_positions"].astype(int)
    bt_dates = weights["bt_dates"]
    # Map bt positions to global panel indices.
    date_to_idx = {str(d.date()): i for i, d in enumerate(data["dates"])}
    global_idx = np.array([date_to_idx[str(d)[:10]] for d in bt_dates])

    strategies = [
        "black_litterman",
        "mvo_plugin",
        "mvo_robust_factor_fixed",
        "dfl_deterministic",
        "dfl_adaptive_calibrated",
    ]
    out = {
        "meta": {
            "n_draws": n_draws,
            "label": "post-hoc local instability diagnostic; no retraining",
            "scales": [0.1, 0.25],
            "rmse_calibration_pct": rmse,
        },
        "by_strategy": {},
    }
    for s in strategies:
        w_all = weights[f"w_{s}"]
        prev_all = weights[f"prev_{s}"]
        out["by_strategy"][s] = {}
        for scale in (0.1, 0.25):
            rng = np.random.default_rng(
                expcfg.seed + 777 + 100 * strategies.index(s) + int(scale * 100)
            )
            sigma = scale * rmse
            vals = []
            for jj, tj in enumerate(test_positions):
                t = int(global_idx[tj])
                w0 = w_all[tj]
                wp = prev_all[tj]
                cov = data["cov_lw"][t]
                if s == "black_litterman":
                    # Perturb the view; Black-Litterman is applied once inside the loop.
                    mu0 = mu_mse[t]
                elif s in ("mvo_plugin", "mvo_robust_factor_fixed"):
                    mu0 = mu_mse[t]
                elif s == "dfl_deterministic":
                    mu0 = mu_det[t]
                elif s == "dfl_adaptive_calibrated":
                    mu0 = mu_ad[t]
                for _ in range(n_draws):
                    mu_p = mu0 + rng.normal(0.0, sigma, size=N)
                    if s == "black_litterman":
                        mu_use = black_litterman_returns(
                            mu_p, cov, pcfg.gamma, w_eq, tau=0.25
                        )
                        w_p = solve_mvo(mu_use, cov, wp, pcfg)
                    elif s == "mvo_plugin":
                        w_p = solve_mvo(mu_p, cov, wp, pcfg)
                    elif s == "mvo_robust_factor_fixed":
                        w_p = solve_mvo(
                            mu_p,
                            cov,
                            wp,
                            pcfg,
                            robust_radius=r_factor,
                            L=proj["L_factor"][t],
                        )
                    elif s == "dfl_deterministic":
                        w_p = solve_mvo(mu_p, cov, wp, pcfg)
                    else:
                        w_p = solve_mvo(
                            mu_p,
                            cov,
                            wp,
                            pcfg,
                            robust_radius=float(radius_adaptive[t]),
                            L=proj["L_factor"][t],
                        )
                    vals.append(one_way_turnover(w_p, w0))
            out["by_strategy"][s][f"{scale:.2f}"] = {
                "sigma_pct": float(sigma),
                "mean_noise_one_way_instability": float(np.mean(vals)),
                "median_noise_one_way_instability": float(np.median(vals)),
            }
            print(s, scale, "mean", round(float(np.mean(vals)), 4), flush=True)
    (C.ARTIFACTS / "instability_local.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("Wrote artifacts/instability_local.json")


if __name__ == "__main__":
    main()
