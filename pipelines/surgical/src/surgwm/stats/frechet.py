"""Frechet distance between two feature sets (FVD from stored I3D / VideoMAE features)."""

from __future__ import annotations

import numpy as np


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """||mu_a - mu_b||^2 + Tr(C_a + C_b - 2 (C_a C_b)^(1/2)) with population covariances, as cdfvd.

    ``a``, ``b``: (n, d) features; tier A passes float64. The real part of the matrix square root
    is taken (scipy.linalg.sqrtm, ``disp=False``).
    """
    import scipy.linalg

    mu_a, mu_b = a.mean(0), b.mean(0)
    ca = a.T @ a / len(a) - np.outer(mu_a, mu_a)
    cb = b.T @ b / len(b) - np.outer(mu_b, mu_b)
    s, _ = scipy.linalg.sqrtm(ca @ cb, disp=False)
    return float(np.real(((mu_a - mu_b) ** 2).sum() + np.trace(ca + cb - 2 * s)))
