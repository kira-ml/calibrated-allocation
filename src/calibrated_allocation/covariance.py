"""Covariance estimators and matrix helpers.

All return inputs are decimal daily returns with shape (T, N). Outputs are
monthly covariance matrices in percent-squared units unless stated otherwise.
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf

import nonlinshrink as nls


def _to_monthly_pct(cov_daily: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov_daily, dtype=float) * 21.0 * 1e4
    cov = 0.5 * (cov + cov.T)
    return cov


def ledoit_wolf_linear(R: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf linear shrinkage (sklearn implementation)."""
    lw = LedoitWolf(assume_centered=False).fit(R)
    return _to_monthly_pct(lw.covariance_)


def ledoit_wolf_nonlinear(R: np.ndarray) -> np.ndarray:
    """Analytical nonlinear shrinkage (Ledoit & Wolf 2020).

    Uses the `nonlinshrink` implementation of the analytical formula.
    """
    cov = nls.shrink_cov(np.asarray(R, dtype=float))
    return _to_monthly_pct(cov)


def rmt_clean(R: np.ndarray) -> np.ndarray:
    """Marchenko-Pastur eigenvalue cleaning on the correlation matrix.

    Eigenvalues above the upper MP edge are kept; bulk eigenvalues are replaced
    by their average so that the trace is preserved. The cleaned correlation
    matrix is rescaled by sample volatilities.
    """
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    sd = R.std(axis=0, ddof=1)
    sd = np.where(sd > 1e-12, sd, 1e-12)
    corr = np.corrcoef(R, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    vals, vecs = np.linalg.eigh(corr)
    vals = np.maximum(vals, 1e-12)
    q = N / T
    upper = (1.0 + np.sqrt(q)) ** 2
    keep = vals > upper
    if keep.sum() == 0:
        cleaned_vals = np.full_like(vals, vals.mean())
    else:
        bulk_mean = vals[~keep].mean() if (~keep).any() else vals.mean()
        cleaned_vals = np.where(keep, vals, bulk_mean)
    corr_clean = (vecs * cleaned_vals) @ vecs.T
    # Rescale to correlation diagonal of one.
    d = np.sqrt(np.clip(np.diag(corr_clean), 1e-12, None))
    corr_clean = corr_clean / np.outer(d, d)
    np.fill_diagonal(corr_clean, 1.0)
    cov_daily = corr_clean * np.outer(sd, sd)
    return _to_monthly_pct(cov_daily)


def nearest_psd(A: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    A = 0.5 * (A + A.T)
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, floor)
    return (vecs * vals) @ vecs.T


def matrix_sqrt(A: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    """Symmetric PSD square root."""
    A = 0.5 * (A + A.T)
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, floor)
    return (vecs * np.sqrt(vals)) @ vecs.T


def matrix_inv_sqrt(A: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    """Symmetric inverse square root."""
    A = 0.5 * (A + A.T)
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, floor)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def projected_ambiguity_shape(
    Sigma: np.ndarray, n_factors: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return (L, P) for a factor-projected ellipsoid.

    L = Sigma^{1/2} P where P projects onto the top-k eigenvectors of Sigma.
    The robust penalty is radius * ||L^T w||_2, the support function of the
    ellipsoid whose error covariance is L L^T. With n_factors=None, L is the
    full Sigma^{1/2} and P is the identity.
    """
    Sigma = 0.5 * (Sigma + Sigma.T)
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, 1e-10)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    N = Sigma.shape[0]
    if n_factors is None or n_factors >= N:
        P = np.eye(N)
    else:
        P = vecs[:, :n_factors] @ vecs[:, :n_factors].T
    sqrt_S = (vecs * np.sqrt(vals)) @ vecs.T
    L = sqrt_S @ P
    L = 0.5 * (L + L.T)
    return L, P


def factor_covariance(Sigma: np.ndarray, n_factors: int = 5) -> np.ndarray:
    """Statistical factor covariance: top-k systematic PCA plus diagonal residual.

    The systematic covariance is the rank-k spectral component. Residual variances
    are the remaining diagonal after removing systematic variance, floored to remain
    positive definite. Trace is approximately preserved if residual variances are
    nonnegative (otherwise residual is floored and trace rises slightly).
    """
    Sigma = 0.5 * (np.asarray(Sigma, dtype=float) + np.asarray(Sigma, dtype=float).T)
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, 0.0)
    order = np.argsort(vals)[::-1]
    k = max(1, min(int(n_factors), Sigma.shape[0]))
    V = vecs[:, order[:k]]
    vals_k = vals[order[:k]]
    systematic = (V * vals_k) @ V.T
    residual = np.maximum(np.diag(Sigma) - np.diag(systematic), 1e-8)
    out = systematic + np.diag(residual)
    return 0.5 * (out + out.T)


def effective_rank(Sigma: np.ndarray) -> float:
    """Participation ratio of covariance eigenvalues; 1 = single-factor, N = isotropic."""
    vals = np.maximum(np.linalg.eigvalsh(0.5 * (Sigma + Sigma.T)), 0.0)
    s = vals.sum()
    return float((s * s) / float((vals * vals).sum())) if s > 0 else 0.0


def ambiguity_factor(Sigma: np.ndarray, n_factors: int | None) -> np.ndarray:
    """Compact factor B of shape (k, N) with ||B w||_2 = ||L^T w||_2.

    B = diag(sqrt(lambda_k)) V_k^T for the top-k eigenvectors of Sigma. For
    n_factors=None, k=N and B = Sigma^{1/2}.
    """
    Sigma = 0.5 * (Sigma + Sigma.T)
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, 1e-10)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    N = Sigma.shape[0]
    k = N if (n_factors is None or n_factors >= N) else int(n_factors)
    return np.sqrt(vals[:k])[:, None] * vecs[:, :k].T


def projected_mahalanobis(
    x: np.ndarray, Sigma: np.ndarray, n_factors: int | None
) -> float:
    """sqrt(x^T Sigma^{-1/2} P Sigma^{-1/2} x) for the projected ellipsoid."""
    Sigma = 0.5 * (Sigma + Sigma.T)
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, 1e-10)
    N = Sigma.shape[0]
    if n_factors is None or n_factors >= N:
        z = vecs.T @ x / np.sqrt(vals)
        return float(np.linalg.norm(z))
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]
    z = vecs.T @ x / np.sqrt(np.maximum(vals[order], 1e-10))
    return float(np.linalg.norm(z[:n_factors]))
