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
