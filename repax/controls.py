"""Matched controls for one direction. Supply calibration and scoring rows separately."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def matheron(U, V, w, u, v):
    """U,V are the 96 calibration pairs. u,v are fresh anchors."""
    A = U - U.mean(0)
    K = A @ A.T
    ridge = 100 * np.trace(K) / A.shape[1]
    if ridge == 0:
        return v.copy()
    return v + (w - u) @ A.T @ np.linalg.solve(
        K + ridge * np.eye(len(K)), V - V.mean(0)
    )


def pools(x, y, rng):
    """Combine the uncorrected block x and Matheron prediction y."""
    permutation = rng.permutation(len(x))
    linear = np.where((permutation < round(len(x) / 4))[:, None], y, x)
    _, col = linear_sum_assignment(cdist(x, y, "sqeuclidean"))
    return {"LinearPool": linear, "W2Pool": 0.625 * x + 0.375 * y[col]}


def coral(source, target, x):
    """Whiten and recolor through thin SVDs, with a 100 I ridge."""

    def transform(z, ref, power):
        _, s, vt = np.linalg.svd(ref - ref.mean(0), full_matrices=False)
        gains = (s * s / (len(ref) - 1) + 100) ** power - 100**power
        return 100**power * z + ((z @ vt.T) * gains) @ vt

    white = transform(x - source.mean(0), source, -0.5)
    return target.mean(0) + transform(white, target, 0.5)
