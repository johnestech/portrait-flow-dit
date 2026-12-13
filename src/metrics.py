from __future__ import annotations

import numpy as np


def compute_feature_stats(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute float64 mean vector and unbiased covariance matrix over [N, D] features."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected 2D feature matrix with N >= 2, got shape {arr.shape}")
    mu = np.mean(arr, axis=0)
    sigma = np.cov(arr, rowvar=False)
    return mu, np.atleast_2d(sigma)


def _symmetric_matrix_sqrt(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Fréchet Distance between two Gaussians in float64 via symmetric eigendecomposition.

    Uses Tr((S1 S2)^{1/2}) = Tr((S1^{1/2} S2 S1^{1/2})^{1/2}), which is mathematically identical
    to scipy.linalg.sqrtm(S1 @ S2) for PSD covariances while staying real and stable on rank-deficient inputs.
    """
    m1 = np.atleast_1d(np.asarray(mu1, dtype=np.float64))
    m2 = np.atleast_1d(np.asarray(mu2, dtype=np.float64))
    s1 = np.atleast_2d(np.asarray(sigma1, dtype=np.float64))
    s2 = np.atleast_2d(np.asarray(sigma2, dtype=np.float64))

    diff = m1 - m2
    s1_sym = 0.5 * (s1 + s1.T)
    s2_sym = 0.5 * (s2 + s2.T)

    # Regularize only if trace is degenerate; symmetric eigh handles exact PSD matrices directly.
    s1_sqrt = _symmetric_matrix_sqrt(s1_sym)
    inner = s1_sqrt @ s2_sym @ s1_sqrt
    inner_sym = 0.5 * (inner + inner.T)
    eigvals = np.linalg.eigvalsh(inner_sym)
    if not np.isfinite(eigvals).all():
        eye = np.eye(s1.shape[0], dtype=np.float64) * eps
        s1_sqrt = _symmetric_matrix_sqrt(s1_sym + eye)
        inner = s1_sqrt @ (s2_sym + eye) @ s1_sqrt
        eigvals = np.linalg.eigvalsh(0.5 * (inner + inner.T))

    tr_covmean = float(np.sum(np.sqrt(np.clip(eigvals, a_min=0.0, a_max=None))))
    dist = float(diff @ diff + np.trace(s1_sym) + np.trace(s2_sym) - 2.0 * tr_covmean)
    return max(dist, 0.0)
