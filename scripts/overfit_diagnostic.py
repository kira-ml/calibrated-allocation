"""Exploratory diagnostic: what the optimizer's curse looks like with an overfit MSE net.

The pre-registered plug-in baseline uses training-tail early stopping. This script
trains the original 400-epoch MSE network and shows why early stopping matters: its
claimed gain from optimization is largely illusory, and shrinking the forecast improves
realized performance. Label: exploratory post-hoc diagnostic, not a pre-registered test.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np

from calibrated_allocation import config as C
from calibrated_allocation.data import load_dataset, split_indices
from calibrated_allocation.experiment import forecast_quality
from calibrated_allocation.metrics import performance_stats
from calibrated_allocation.models import predict_mu, train_mse
from calibrated_allocation.portfolio import drift_weights, equal_weight, solve_mvo


def main() -> None:
    expcfg = C.ExperimentConfig()
    pcfg, mcfg = expcfg.portfolio, expcfg.model
    overfit_cfg = dataclasses.replace(
        mcfg, mse_val_months=0, mse_epochs=400, mse_patience=0
    )
    data = load_dataset()
    splits = split_indices(data["dates"])
    tr, te = splits["train"], splits["test"]
    N = len(data["universe"])
    w_eq = equal_weight(N)

    model, hist, info = train_mse(data["X"][tr], data["target"][tr], overfit_cfg)
    mu = predict_mu(model, data["X"])
    fq = forecast_quality(mu, data["target"], splits)
    print("Overfit MSE trained; final train loss", hist[-1], "info", info)
    print("Forecast quality", json.dumps(fq, indent=2))

    dates = data["dates"]
    bt_idx = np.where((dates >= C.WARMUP_START) & (dates <= C.TEST_END))[0]
    test_set = set(te.tolist())
    test_positions = np.array([j for j, t in enumerate(bt_idx) if int(t) in test_set])
    test_global = bt_idx[test_positions]
    rf = data["rf_next"][test_global]

    def simulate(mu_scaled):
        w_prev = w_eq.copy()
        rows = []
        for j, t in enumerate(bt_idx):
            t = int(t)
            w = solve_mvo(mu_scaled[t], data["cov_lw"][t], w_prev, pcfg)
            turn = float(np.abs(w - w_prev).sum())
            r = data["ret_next"][t]
            net = float(w @ r - pcfg.cost_pct * turn)
            rows.append(
                (
                    j,
                    w,
                    w_prev.copy(),
                    net,
                    0.5 * turn,
                    float(mu_scaled[t] @ (w - w_eq)),
                    float(r @ (w - w_eq)),
                )
            )
            w_prev = drift_weights(w, r)
        test_rows = [rows[p] for p in test_positions]
        net = np.array([x[3] for x in test_rows])
        to = np.array([x[4] for x in test_rows])
        st = performance_stats(net, rf, to)
        pred_gain = np.array([x[5] for x in test_rows])
        real_gain = np.array([x[6] for x in test_rows])
        st["predicted_gain_ann_pct"] = float(pred_gain.mean() * 12.0)
        st["realized_gain_ann_pct"] = float(real_gain.mean() * 12.0)
        st["optimism_gap_ann_pct"] = float((pred_gain.mean() - real_gain.mean()) * 12.0)
        st["realized_to_predicted_ratio"] = (
            float(real_gain.sum() / pred_gain.sum())
            if abs(pred_gain.sum()) > 1e-12
            else float("nan")
        )
        return st

    lam_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    curve = {}
    for lam in lam_grid:
        st = simulate(lam * mu)
        curve[f"{lam:.2f}"] = {
            "sharpe": st["sharpe"],
            "ann_geometric_return_pct": st["ann_geometric_return_pct"],
            "ann_vol_pct": st["ann_vol_pct"],
            "max_drawdown_pct": st["max_drawdown_pct"],
            "avg_one_way_turnover": st["avg_one_way_turnover"],
        }
        print(
            f"lambda {lam:.2f}: Sharpe {st['sharpe']:.3f}, ann geo {st['ann_geometric_return_pct']:.2f}%, turnover {st['avg_one_way_turnover']:.3f}"
        )
    base = simulate(mu)
    # Simple linear ridge forecast as an extra parsimonious ML baseline.
    from sklearn.linear_model import Ridge

    ridge = Ridge(alpha=10.0).fit(
        data["X"][tr].reshape(-1, data["X"].shape[-1]), data["target"][tr].ravel()
    )
    mu_ridge = ridge.predict(data["X"].reshape(-1, data["X"].shape[-1])).reshape(
        len(data["dates"]), N
    )
    mu_ridge -= mu_ridge.mean(axis=1, keepdims=True)
    ridge_stats = simulate(mu_ridge)
    ridge_fq = forecast_quality(mu_ridge, data["target"], splits)
    print(
        "Ridge plug-in:",
        json.dumps({"stats": ridge_stats, "forecast_quality": ridge_fq}, indent=2),
    )
    out = {
        "label": "exploratory post-hoc diagnostic; overfit 400-epoch MSE net and ridge plug-in, not the pre-registered baseline",
        "train_final_mse": hist[-1],
        "forecast_quality": fq,
        "lambda_1": base,
        "shrinkage_curve": curve,
        "ridge_plugin": {"stats": ridge_stats, "forecast_quality": ridge_fq},
    }
    (C.ARTIFACTS / "overfit_diagnostic.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps({"lambda_1": base, "shrinkage_curve": curve}, indent=2))


if __name__ == "__main__":
    main()
