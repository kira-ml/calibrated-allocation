import copy
import json

import numpy as np
import pandas as pd
import pytest

from calibrated_allocation.conformal import (
    apply_mondrian_radius,
    calibrate_mondrian_adaptive_radius,
    coverage_report,
)
from calibrated_allocation.data import load_dataset
from calibrated_allocation.diagnostics import (
    bootstrap_pvalue,
    cost_sensitivity,
    holm_adjust,
    seed_summary,
    subperiod_table,
)
from calibrated_allocation.models import (
    fit_ridge_forecaster,
    predict_radius,
    train_scale_quantile,
)
from calibrated_allocation.provenance import sha256_json, write_manifest
from calibrated_allocation.cli import main as cli_main
from calibrated_allocation.validation import (
    DataValidationError,
    validate_panel,
    verify_manifest,
)


def test_validate_panel_passes_and_detects_tampering():
    data = load_dataset()
    summary = validate_panel(data)
    assert summary["n_assets"] == 50
    assert summary["n_months"] == 262
    assert summary["min_cov_eigenvalue"] > 0
    bad = copy.deepcopy(
        {
            k: data[k]
            for k in (
                "dates",
                "X",
                "state",
                "state_z",
                "target",
                "ret_next",
                "rf_next",
                "cov_lw",
                "cov_nl",
                "cov_rmt",
                "monthly_hist",
                "universe",
            )
        }
    )
    bad["target"][0, 0] += 1.0
    with pytest.raises(DataValidationError, match="demeaned"):
        validate_panel(bad)


def test_statistical_diagnostics():
    assert abs(bootstrap_pvalue(0.994) - 0.012) < 1e-9
    assert bootstrap_pvalue(0.5) == 1.0
    holm = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(holm["a"]["p_holm"] - 0.03) < 1e-12
    assert abs(holm["c"]["p_holm"] - 0.06) < 1e-12
    assert abs(holm["b"]["p_holm"] - 0.06) < 1e-12

    rng = np.random.default_rng(0)
    T = 20
    gross = rng.normal(1.0, 2.0, size=T)
    turn = rng.uniform(0.2, 0.5, size=T)
    rf = np.full(T, 0.2)
    grid = cost_sensitivity(gross, turn, rf, cost_bps=(0, 10))
    assert set(grid) == {"0", "10"}
    assert grid["0"]["sharpe"] > grid["10"]["sharpe"]
    net10 = gross - (10.0 / 100.0) * turn
    from calibrated_allocation.metrics import performance_stats

    expected = performance_stats(net10, rf, 0.5 * turn)["sharpe"]
    assert abs(grid["10"]["sharpe"] - expected) < 1e-12

    dates = pd.date_range("2019-01-31", periods=T, freq="ME")
    sub = subperiod_table(gross, rf, dates, 0.5 * turn)
    assert sub["full"]["n"] == T
    assert sub["first_half_2019_2022"]["n"] + sub["second_half_2023_2026"]["n"] == T

    long = pd.DataFrame(
        {
            "strategy": ["a", "a", "b", "b"],
            "seed": [1, 2, 1, 2],
            "sharpe": [0.5, 0.7, 0.1, 0.3],
            "avg_effective_n": [10.0, 10.0, 20.0, 20.0],
        }
    )
    summ = seed_summary(long).set_index("strategy")
    assert abs(summ.loc["a", "sharpe_mean"] - 0.6) < 1e-12
    assert abs(summ.loc["a", "sharpe_std"] - np.std([0.5, 0.7], ddof=1)) < 1e-12
    assert int(summ.loc["a", "n_seeds"]) == 2


def _mondrian_synthetic(T=240, N=6, seed=3):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N))
    cov = A @ A.T / N + 0.5 * np.eye(N)
    Sigma = cov * 3.0
    regimes = np.where(rng.random(T) > 0.5, "high_vol", "low_vol")
    mu = np.zeros((T, N))
    # Low and high regimes have different residual scales; raw radius is constant.
    scale = np.where(regimes == "high_vol", 2.0, 1.0)
    target = rng.normal(0.0, 1.0, size=(T, N)) * scale[:, None]
    target -= target.mean(axis=1, keepdims=True)
    return mu, target, np.repeat(Sigma[None, :, :], T, axis=0), regimes, np.ones(T)


def test_mondrian_conformal_applies_regime_multipliers():
    mu, y, Sigma, regimes, raw = _mondrian_synthetic()
    cal, test = slice(0, 160), slice(160, 240)
    fit = calibrate_mondrian_adaptive_radius(
        mu[cal], raw[cal], y[cal], Sigma[cal], regimes[cal], n_factors=3, alpha=0.2
    )
    assert set(fit["q_by_regime"]) == {"high_vol", "low_vol"}
    assert fit["q_by_regime"]["high_vol"] != fit["q_by_regime"]["low_vol"]
    radius = apply_mondrian_radius(
        raw, regimes, fit["q_by_regime"], fit["pooled_quantile"]
    )
    # Use the package's projected score for consistency with its factor definition.
    from calibrated_allocation.conformal import projected_scores

    scores = projected_scores(mu[test], y[test], Sigma[test], n_factors=3)
    rep = coverage_report(scores, radius[test], regimes=regimes[test])
    assert rep["coverage"] >= 0.75
    assert set(rep["by_regime"]) == {"high_vol", "low_vol"}


def test_scale_quantile_pretraining_is_state_sensitive():
    rng = np.random.default_rng(7)
    T, N = 90, 6
    state_z = rng.normal(size=(T, 2))
    high = state_z[:, 0] > 0
    mu = rng.normal(0.0, 0.3, size=(T, N))
    mu -= mu.mean(axis=1, keepdims=True)
    noise = rng.normal(0.0, 1.0, size=(T, N))
    target = mu + noise * np.where(high, 2.5, 0.8)[:, None]
    target -= target.mean(axis=1, keepdims=True)
    A = np.repeat(np.eye(N)[None, :, :], T, axis=0) * 0.1
    net, hist = train_scale_quantile(
        state_z,
        mu,
        target,
        A,
        disp_mean=0.0,
        disp_std=1.0,
        alpha=0.10,
        n_factors=5,
        epochs=250,
        lr=8e-3,
        weight_decay=1e-3,
        seed=11,
    )
    mu_hat = mu.copy()
    radii = predict_radius(net, state_z, mu_hat, 0.0, 1.0)
    assert hist[-1] < hist[0]
    assert radii[high].mean() > 1.25 * radii[~high].mean()


def test_ridge_forecaster_demeans_and_selects_alpha():
    rng = np.random.default_rng(4)
    T, N, F = 80, 5, 3
    X = rng.normal(size=(T, N, F))
    signal = 0.15 * X[:, :, 0]
    y = signal - signal.mean(axis=1, keepdims=True) + rng.normal(0, 1.0, size=(T, N))
    pred, info = fit_ridge_forecaster(X, y, X, alphas=(0.1, 10.0), val_months=16)
    assert pred.shape == (T, N)
    assert np.allclose(pred.mean(axis=1), 0.0, atol=1e-10)
    assert info["alpha"] in (0.1, 10.0)
    assert info["val_mse"] is not None


def test_cli_info_and_validate(capsys):
    assert cli_main(["info"]) == 0
    payload = json.loads(capsys.readouterr().out)
    from calibrated_allocation import __version__

    assert payload["version"] == __version__
    assert "environment" in payload
    assert cli_main(["validate"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["checks"]["panel"]["n_assets"] == 50


def test_manifest_is_deterministic_and_lists_outputs(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    (d / "a.txt").write_text("hello", encoding="utf-8")
    m1 = write_manifest(d, root=tmp_path, config={"x": 1})
    m2 = write_manifest(d, root=tmp_path, config={"x": 1})
    data = json.loads(m1.read_text(encoding="utf-8"))
    assert "a.txt" in data["outputs"]
    assert len(data["outputs"]["a.txt"]["sha256"]) == 64
    assert sha256_json({"b": 2, "a": 1}) == sha256_json({"a": 1, "b": 2})
    assert m1.exists() and m2.exists()
    assert verify_manifest(d)["ok"] is True
    (d / "a.txt").write_text("tampered", encoding="utf-8")
    check = verify_manifest(d)
    assert check["ok"] is False
    assert check["mismatched"] == ["a.txt"]
