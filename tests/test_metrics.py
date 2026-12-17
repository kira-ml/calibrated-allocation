import numpy as np

from calibrated_allocation.metrics import (
    bootstrap_difference,
    max_drawdown_pct,
    performance_stats,
)


def test_max_drawdown_known_path():
    r = np.array([10.0, -50.0, 10.0])  # 1.1 -> 0.55 -> 0.605, drawdown -50%
    assert abs(max_drawdown_pct(r) - (-50.0)) < 1e-9


def test_performance_stats_basic_identities():
    r = np.array([1.0, -0.5, 2.0, 0.3, -1.0, 0.7, 0.2, -0.2, 1.1, 0.4, -0.3, 0.9])
    rf = np.zeros_like(r)
    st = performance_stats(r, rf, np.full_like(r, 0.1))
    assert st["n_months"] == 12
    assert abs(st["ann_mean_return_pct"] - r.mean() * 12) < 1e-9
    assert st["max_drawdown_pct"] <= 0
    assert abs(st["avg_one_way_turnover"] - 0.1) < 1e-12
    assert st["sharpe"] == st["sharpe"]  # not NaN


def test_bootstrap_difference_reproducible_and_sign():
    rng = np.random.default_rng(0)
    a = 0.5 + rng.normal(0, 1.0, size=120)
    b = 0.1 + rng.normal(0, 1.0, size=120)
    rf = np.zeros(120)
    x = bootstrap_difference(a, b, rf, n_boot=200, seed=7)
    y = bootstrap_difference(a, b, rf, n_boot=200, seed=7)
    assert x == y
    assert x["delta_sharpe"] > 0
    assert x["delta_sharpe_ci95"][0] <= x["delta_sharpe_ci95"][1]
