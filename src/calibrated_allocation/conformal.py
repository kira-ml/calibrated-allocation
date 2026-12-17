"""Split conformal calibration for ellipsoidal ambiguity sets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .covariance import projected_mahalanobis


def projected_scores(
    mu_hat: np.ndarray,
    target: np.ndarray,
    Sigma: np.ndarray,
    n_factors: int | None,
) -> np.ndarray:
    """Projected Mahalanobis residual score for each month."""
    T = mu_hat.shape[0]
    out = np.empty(T)
    for t in range(T):
        out[t] = projected_mahalanobis(target[t] - mu_hat[t], Sigma[t], n_factors)
    return out


def conformal_order_stat(scores: np.ndarray, alpha: float) -> tuple[float, float]:
    """Return (selected order statistic, reported level k/n) for split conformal.

    k = ceil((n+1)(1-alpha)); if k > n the quantile is +inf. The selected value is
    the k-th smallest score, not numpy's 'higher' off-by-one.
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf"), 1.0
    return float(np.sort(scores)[k - 1]), float(k / n)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile with the (n+1) correction."""
    q, _ = conformal_order_stat(scores, alpha)
    return q


def calibrate_fixed_radius(
    mu_calib: np.ndarray,
    target_calib: np.ndarray,
    Sigma_calib: np.ndarray,
    n_factors: int | None,
    alpha: float,
) -> dict:
    scores = projected_scores(mu_calib, target_calib, Sigma_calib, n_factors)
    q, level = conformal_order_stat(scores, alpha)
    return {
        "scores": scores,
        "quantile": q,
        "radius": q,
        "alpha": alpha,
        "n_calib": len(scores),
        "level": level,
    }


def calibrate_adaptive_radius(
    mu_calib: np.ndarray,
    raw_radius_calib: np.ndarray,
    target_calib: np.ndarray,
    Sigma_calib: np.ndarray,
    n_factors: int | None,
    alpha: float,
) -> dict:
    """Conformalized quantile calibration: r(x) = q_hat * raw_radius(x)."""
    scores = projected_scores(mu_calib, target_calib, Sigma_calib, n_factors)
    raw = np.clip(np.asarray(raw_radius_calib, dtype=float), 1e-6, None)
    ratios = scores / raw
    q, level = conformal_order_stat(ratios, alpha)
    return {
        "scores": scores,
        "raw_radius": raw,
        "ratios": ratios,
        "quantile": q,
        "alpha": alpha,
        "n_calib": len(scores),
        "level": level,
    }


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> float:
    """Weighted empirical quantile at level 1-alpha (higher-type, conservative)."""
    s = np.asarray(scores, dtype=float)
    w = np.asarray(weights, dtype=float)
    if s.shape != w.shape or len(s) == 0:
        raise ValueError("scores and weights must be nonempty arrays of equal length")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be nonnegative with positive sum")
    order = np.argsort(s)
    s_sorted = s[order]
    w_sorted = w[order]
    cdf = np.cumsum(w_sorted) / w_sorted.sum()
    idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    idx = min(idx, len(s_sorted) - 1)
    return float(s_sorted[idx])


def calibrate_weighted_adaptive_radius(
    mu_calib: np.ndarray,
    raw_radius_calib: np.ndarray,
    target_calib: np.ndarray,
    Sigma_calib: np.ndarray,
    n_factors: int | None,
    alpha: float,
    half_life_months: float = 18.0,
) -> dict:
    """Time-decay weighted CQR multiplier for potential distribution shift.

    More recent calibration months receive exponentially larger weight with
    half-life `half_life_months`. This is a weighted exchangeability diagnostic,
    not a finite-sample guarantee under arbitrary regime shift.
    """
    scores = projected_scores(mu_calib, target_calib, Sigma_calib, n_factors)
    raw = np.clip(np.asarray(raw_radius_calib, dtype=float), 1e-6, None)
    ratios = scores / raw
    age = np.arange(len(ratios) - 1, -1, -1, dtype=float)
    weights = 0.5 ** (age / max(float(half_life_months), 1e-6))
    q = weighted_conformal_quantile(ratios, weights, alpha)
    return {
        "scores": scores,
        "ratios": ratios,
        "quantile": float(q),
        "weights": weights,
        "half_life_months": float(half_life_months),
        "alpha": alpha,
        "n_calib": int(len(scores)),
    }


def online_aci_radius(
    scores: np.ndarray,
    raw_radius: np.ndarray,
    alpha: float,
    q_init: float,
    eta: float = 0.05,
    q_min: float = 0.1,
    q_max: float = 10.0,
) -> dict:
    """Causal Adaptive Conformal Inference (ACI) multiplier path.

    At step t the radius is q_t * raw_t; only after observing score_t is q updated:
    q_{t+1} = clip(q_t + eta * (1{score_t > radius_t} - alpha), q_min, q_max).
    No future score is used to set the current radius.
    """
    s = np.asarray(scores, dtype=float)
    raw = np.clip(np.asarray(raw_radius, dtype=float), 1e-6, None)
    if s.shape != raw.shape:
        raise ValueError("scores and raw_radius must share a shape")
    q = float(np.clip(q_init, q_min, q_max))
    radii = np.empty(len(s), dtype=float)
    q_path = np.empty(len(s), dtype=float)
    errs = np.empty(len(s), dtype=float)
    for i in range(len(s)):
        r = q * raw[i]
        radii[i] = r
        q_path[i] = q
        err = 1.0 if s[i] > r + 1e-12 else 0.0
        errs[i] = err
        q = float(np.clip(q + eta * (err - alpha), q_min, q_max))
    return {
        "radii": radii,
        "q_path": q_path,
        "errors": errs,
        "coverage": float(1.0 - errs.mean()),
        "alpha": alpha,
        "eta": eta,
        "q_init": float(q_init),
        "q_final": float(q_path[-1]) if len(q_path) else float(q_init),
    }


def calibrate_mondrian_adaptive_radius(
    mu_calib: np.ndarray,
    raw_radius_calib: np.ndarray,
    target_calib: np.ndarray,
    Sigma_calib: np.ndarray,
    regimes_calib: np.ndarray,
    n_factors: int | None,
    alpha: float,
    min_regime_calib: int = 5,
) -> dict:
    """Mondrian (group-conditional) CQR multiplier by ex-ante volatility regime.

    Regimes with fewer than `min_regime_calib` calibration observations fall back
    to the pooled quantile. Regimes are known before the outcome, so this remains
    a valid split-conformal group calibration under within-regime exchangeability.
    """
    scores = projected_scores(mu_calib, target_calib, Sigma_calib, n_factors)
    raw = np.clip(np.asarray(raw_radius_calib, dtype=float), 1e-6, None)
    ratios = scores / raw
    regimes = np.asarray(regimes_calib).astype(str)
    pooled_q, pooled_level = conformal_order_stat(ratios, alpha)
    q_by_regime: dict[str, float] = {}
    for regime in sorted(set(regimes)):
        mask = regimes == regime
        if int(mask.sum()) >= min_regime_calib:
            q, _ = conformal_order_stat(ratios[mask], alpha)
        else:
            q = pooled_q
        q_by_regime[regime] = float(q)
    return {
        "scores": scores,
        "raw_radius": raw,
        "ratios": ratios,
        "pooled_quantile": float(pooled_q),
        "q_by_regime": q_by_regime,
        "alpha": alpha,
        "n_calib": int(len(scores)),
        "level": pooled_level,
    }


def apply_mondrian_radius(
    raw_radius: np.ndarray,
    regimes: np.ndarray,
    q_by_regime: dict[str, float],
    pooled_quantile: float,
) -> np.ndarray:
    """Apply regime-specific conformal multipliers to raw radii."""
    raw = np.clip(np.asarray(raw_radius, dtype=float), 1e-6, None)
    regimes = np.asarray(regimes).astype(str)
    q = np.full(len(raw), float(pooled_quantile), dtype=float)
    for regime, value in q_by_regime.items():
        q[regimes == regime] = float(value)
    return raw * q


def coverage_report(
    scores: np.ndarray,
    radius: np.ndarray,
    dates: np.ndarray | pd.DatetimeIndex | None = None,
    regimes: np.ndarray | None = None,
) -> dict:
    scores = np.asarray(scores)
    radius = np.asarray(radius)
    covered = scores <= radius + 1e-12
    report = {
        "coverage": float(covered.mean()),
        "mean_score": float(scores.mean()),
        "median_score": float(np.median(scores)),
        "mean_radius": float(radius.mean()),
        "median_radius": float(np.median(radius)),
        "n": int(len(scores)),
    }
    if dates is not None:
        d = pd.DatetimeIndex(dates)
        by_year = {}
        for year in sorted(set(d.year)):
            mask = d.year == year
            by_year[str(year)] = {
                "coverage": float(covered[mask].mean()),
                "n": int(mask.sum()),
                "mean_score": float(scores[mask].mean()),
                "mean_radius": float(radius[mask].mean()),
            }
        report["by_year"] = by_year
    if regimes is not None:
        by_regime = {}
        for r in sorted(set(regimes)):
            mask = np.asarray(regimes) == r
            by_regime[str(r)] = {
                "coverage": float(covered[mask].mean()),
                "n": int(mask.sum()),
                "mean_score": float(scores[mask].mean()),
                "mean_radius": float(radius[mask].mean()),
            }
        report["by_regime"] = by_regime
    return report
