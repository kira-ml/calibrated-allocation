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


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile with the (n+1) correction."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def calibrate_fixed_radius(
    mu_calib: np.ndarray,
    target_calib: np.ndarray,
    Sigma_calib: np.ndarray,
    n_factors: int | None,
    alpha: float,
) -> dict:
    scores = projected_scores(mu_calib, target_calib, Sigma_calib, n_factors)
    q = conformal_quantile(scores, alpha)
    return {
        "scores": scores,
        "quantile": q,
        "radius": q,
        "alpha": alpha,
        "n_calib": len(scores),
        "level": min(1.0, np.ceil((len(scores) + 1) * (1.0 - alpha)) / len(scores)),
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
    q = conformal_quantile(ratios, alpha)
    level = min(1.0, np.ceil((len(scores) + 1) * (1.0 - alpha)) / len(scores))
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
