import numpy as np

from calibrated_allocation.conformal import (
    online_aci_radius,
    weighted_conformal_quantile,
)
from calibrated_allocation.covariance import effective_rank, factor_covariance
from calibrated_allocation.metrics import (
    deflated_sharpe_ratio,
    probabilistic_sharpe_ratio,
)


def _random_cov(n=12, seed=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    return A @ A.T / n + 0.4 * np.eye(n)


def test_factor_covariance_is_psd_and_psd_trace_preserving():
    Sigma = _random_cov()
    F = factor_covariance(Sigma, n_factors=4)
    assert F.shape == Sigma.shape
    assert np.allclose(F, F.T)
    assert np.linalg.eigvalsh(F).min() > 0
    assert abs(np.trace(F) - np.trace(Sigma)) / np.trace(Sigma) < 0.05
    r0, rk = effective_rank(Sigma), effective_rank(F)
    assert 1.0 <= rk <= r0 + 1e-9
    # Diagonal matrices are unchanged by a spectral factor/diagonal split.
    D = np.diag([1.0, 4.0, 2.0, 9.0, 3.0])
    assert np.allclose(factor_covariance(D, 2), D)


def test_weighted_conformal_quantile_is_conservative_and_weight_sensitive():
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    uniform = weighted_conformal_quantile(scores, np.ones(4), alpha=0.25)
    assert uniform >= 2.0
    # Weight the largest score heavily; the higher weighted quantile must rise.
    weighted = weighted_conformal_quantile(
        scores, np.array([1.0, 1.0, 1.0, 100.0]), alpha=0.25
    )
    assert weighted == 4.0
    try:
        weighted_conformal_quantile(scores, np.zeros(4), 0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for zero weights")


def test_online_aci_is_causal_and_updates_after_errors():
    raw = np.ones(5)
    q0 = 1.0
    a = online_aci_radius(
        np.array([5.0, 5.0, 0.1, 0.1, 0.1]), raw, alpha=0.1, q_init=q0, eta=0.1
    )
    b = online_aci_radius(
        np.array([5.0, 0.1, 0.1, 0.1, 0.1]), raw, alpha=0.1, q_init=q0, eta=0.1
    )
    assert a["radii"][0] == b["radii"][0] == q0
    # First observation is a miss in both; q must increase for step 2.
    assert a["q_path"][1] > q0
    assert abs(a["q_path"][1] - (q0 + 0.1 * (1.0 - 0.1))) < 1e-12
    assert 0.0 <= a["coverage"] <= 1.0


def test_probabilistic_and_deflated_sharpe():
    rng = np.random.default_rng(0)
    zero = rng.normal(0.0, 1.0, size=600)
    positive = rng.normal(0.5, 1.0, size=600)
    psr_zero = probabilistic_sharpe_ratio(zero)
    psr_pos = probabilistic_sharpe_ratio(positive)
    assert 0.25 < psr_zero < 0.75
    assert psr_pos > 0.9
    trials = np.array([-0.2, 0.0, 0.2, 0.5, 0.8, 1.1])
    out = deflated_sharpe_ratio(positive, trials)
    assert out["n_trials"] == len(trials)
    assert out["sr0_annual"] > 0
    assert out["dsr"] <= out["psr"] + 1e-12
    one = deflated_sharpe_ratio(positive, np.array([1.0]))
    assert abs(one["dsr"] - one["psr"]) < 1e-12
