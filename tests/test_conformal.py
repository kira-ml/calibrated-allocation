import numpy as np

from calibrated_allocation.conformal import (
    calibrate_adaptive_radius,
    calibrate_fixed_radius,
    conformal_quantile,
    coverage_report,
    projected_scores,
)


def _synthetic(T=400, N=8, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N))
    cov = A @ A.T / N + 0.5 * np.eye(N)
    sig = cov * 4.0
    mu = rng.normal(0.0, 0.3, size=(T, N))
    err = rng.multivariate_normal(np.zeros(N), sig, size=T)
    target = mu + err
    Sigma = np.repeat(sig[None, :, :], T, axis=0)
    return mu, target, Sigma


def test_conformal_quantile_finite_sample_level():
    scores = np.arange(1, 101, dtype=float)
    q = conformal_quantile(scores, 0.1)
    # k = ceil(101*0.9) = 91 -> the 91st smallest score, exactly 91.
    assert q == 91.0


def test_conformal_quantile_returns_inf_when_k_exceeds_n():
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    # k = ceil(5*0.98) = 5 > 4
    assert np.isinf(conformal_quantile(scores, 0.02))


def test_fixed_radius_calibration_achieves_nominal_coverage():
    mu, target, Sigma = _synthetic()
    mu_c, y_c, S_c = mu[:200], target[:200], Sigma[:200]
    mu_t, y_t, S_t = mu[200:], target[200:], Sigma[200:]
    cal = calibrate_fixed_radius(mu_c, y_c, S_c, n_factors=4, alpha=0.1)
    scores_t = projected_scores(mu_t, y_t, S_t, n_factors=4)
    rep = coverage_report(scores_t, np.full(len(scores_t), cal["radius"]))
    assert rep["coverage"] >= 0.80
    assert rep["coverage"] <= 1.0


def test_adaptive_radius_coverage_and_state_dependence():
    mu, target, Sigma = _synthetic()
    rng = np.random.default_rng(4)
    raw = np.exp(rng.normal(0.0, 0.3, size=len(mu)))
    mu_c, y_c, S_c, raw_c = mu[:200], target[:200], Sigma[:200], raw[:200]
    mu_t, y_t, S_t, raw_t = mu[200:], target[200:], Sigma[200:], raw[200:]
    cal = calibrate_adaptive_radius(mu_c, raw_c, y_c, S_c, n_factors=4, alpha=0.1)
    radius_t = cal["quantile"] * raw_t
    scores_t = projected_scores(mu_t, y_t, S_t, n_factors=4)
    rep = coverage_report(
        scores_t, radius_t, regimes=np.where(raw_t > 1, "high", "low")
    )
    assert rep["coverage"] >= 0.80
    assert "by_regime" in rep
    assert np.all(radius_t > 0)


def test_full_space_coverage_is_not_implied_by_factor_radius():
    mu, target, Sigma = _synthetic(T=300, N=10)
    cal = calibrate_fixed_radius(
        mu[:150], target[:150], Sigma[:150], n_factors=2, alpha=0.1
    )
    full = projected_scores(mu[150:], target[150:], Sigma[150:], n_factors=None)
    factor = projected_scores(mu[150:], target[150:], Sigma[150:], n_factors=2)
    rep_factor = coverage_report(factor, np.full(len(factor), cal["radius"]))
    rep_full = coverage_report(full, np.full(len(full), cal["radius"]))
    assert rep_factor["coverage"] >= 0.8
    assert rep_full["coverage"] <= rep_factor["coverage"] + 0.05
