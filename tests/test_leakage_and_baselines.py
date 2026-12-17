import numpy as np
import pandas as pd

from calibrated_allocation.baselines import (
    black_litterman_returns,
    hrp_weights,
    michaud_target_weights,
)
from calibrated_allocation.config import PortfolioConfig
from calibrated_allocation.covariance import (
    ledoit_wolf_linear,
    ledoit_wolf_nonlinear,
    rmt_clean,
)
from calibrated_allocation.data import build_feature_arrays


def _toy_market(seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2001-01-02", "2005-06-30")
    n = 6
    rets = rng.normal(0.0003, 0.015, size=(len(dates), n))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=[f"A{i}" for i in range(n)],
    )
    volume = pd.DataFrame(
        rng.integers(1_000_000, 5_000_000, size=rets.shape),
        index=dates,
        columns=prices.columns,
    )
    rf = pd.Series(1.5, index=dates)
    return prices, volume, rf


def test_features_and_covariance_are_point_in_time():
    prices, volume, rf = _toy_market()
    universe = list(prices.columns)
    rebal = pd.DatetimeIndex(["2004-01-30", "2004-02-27", "2004-03-31", "2004-04-30"])
    base = build_feature_arrays(prices, volume, rf, universe, rebal)
    # Multiply all prices strictly after 2004-02-27 by 5: features and covariance at
    # 2004-02-27 must be unchanged; targets may change.
    cut = pd.Timestamp("2004-02-27")
    prices_future = prices.copy()
    prices_future.loc[prices_future.index > cut] *= 5.0
    alt = build_feature_arrays(prices_future, volume, rf, universe, rebal)
    assert np.allclose(base["X"][1], alt["X"][1], equal_nan=True)
    assert np.allclose(base["state"][1], alt["state"][1], equal_nan=True)
    assert np.allclose(base["cov_lw"][1], alt["cov_lw"][1], equal_nan=True)
    assert np.allclose(base["cov_nl"][1], alt["cov_nl"][1], equal_nan=True)
    assert np.allclose(base["cov_rmt"][1], alt["cov_rmt"][1], equal_nan=True)
    # The next-month target at the cut date depends on future prices, while the
    # prior month's target (which ends at the cut) does not.
    assert not np.allclose(base["target"][1], alt["target"][1])
    assert np.allclose(base["target"][0], alt["target"][0])


def test_covariance_estimators_are_psd_and_sized():
    rng = np.random.default_rng(0)
    R = rng.normal(0, 0.01, size=(252, 12))
    for fn in (ledoit_wolf_linear, ledoit_wolf_nonlinear, rmt_clean):
        cov = fn(R)
        assert cov.shape == (12, 12)
        assert np.allclose(cov, cov.T, atol=1e-10)
        assert np.linalg.eigvalsh(cov).min() > -1e-8


def test_hrp_weights_simplex_and_box_handled_by_tracking():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(10, 10))
    cov = (A @ A.T / 10 + 0.3 * np.eye(10)) * 10
    for mode in ("hrp", "herc"):
        w = hrp_weights(cov, mode)
        assert abs(w.sum() - 1.0) < 1e-10
        assert w.min() >= 0.0


def test_black_litterman_shape_and_equilibrium_fixed_point():
    rng = np.random.default_rng(1)
    N = 8
    A = rng.normal(size=(N, N))
    cov = (A @ A.T / N + np.eye(N)) * 5
    w = np.ones(N) / N
    gamma = 0.05
    pi = gamma * cov @ w
    # With views equal to equilibrium, posterior stays at equilibrium.
    post = black_litterman_returns(pi, cov, gamma, w, tau=0.25)
    assert np.allclose(post, pi, atol=1e-9)


def test_michaud_target_is_simplex():
    rng = np.random.default_rng(5)
    hist = rng.normal(0.5, 5.0, size=(36, 10))
    cfg = PortfolioConfig()
    w = michaud_target_weights(hist, cfg, n_resamples=3, rng=np.random.default_rng(0))
    assert abs(w.sum() - 1.0) < 1e-6
    assert w.min() >= -1e-7
    assert w.max() <= cfg.max_weight + 1e-5
