"""Bounds on finite-sample discrepancy changes."""

import numpy as np
from scipy.spatial.distance import cdist


def av(A):
    n = len(A)
    return (A.sum() - np.trace(A)) / (n * (n - 1))


def pair(X, Y, U, V, h):
    # Gaussian mixture. Terms use reference distances and increments, never the corrected kernel.
    r2 = cdist(X, Y, "sqeuclidean")
    t2 = cdist(U, V, "sqeuclidean")
    rt = (X * U).sum(1)[:, None] + (Y * V).sum(1)[None, :] - X @ V.T - U @ Y.T
    sums = np.zeros(4)
    for s in (0.5 * h, h, 2 * h):
        k = np.exp(-0.5 * r2 / s**2)
        z = (rt + 0.5 * t2) / s**2
        # bound max(k0,k1) by exp(-max(||r||-||v||,0)^2/(2s^2))
        K = np.exp(-0.5 * np.maximum(np.sqrt(r2) - np.sqrt(t2), 0.0) ** 2 / s**2)
        low = -k * z
        high = low + 0.5 * K * z**2
        act = np.exp(-0.5 * cdist(X + U, Y + V, "sqeuclidean") / s**2) - k
        assert (act - low).min() > -1e-10 and (high - act).min() > -1e-10
        sums += np.array([av(act), av(low), av(high), av(-k * rt / s**2)]) / 3
    return sums * 1e6


def certificate(P, R, Q, U, V, h):
    Z = np.zeros_like(Q)
    a = pair(P, P, U, U, h)
    b = pair(R, R, V, V, h)
    c = pair(P, Q, U, Z, h)
    d = pair(R, Q, V, Z, h)
    e = pair(P, R, U, V, h)

    def add(x, y):
        return np.array([x[0] - 2 * y[0], x[2] - 2 * y[1], x[3] - 2 * y[3]])

    return np.stack([add((a + b) / 2, (c + d) / 2), add(a + b, e)])
