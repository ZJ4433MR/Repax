"""Robust probe preprocessing for adaptive Repax. Original samples stay untouched."""

import numpy as np
from .repax_adaptive import AdaptiveRepax
from .preserve import evidence


def _robust_probes(Q, Z, b, c):
    # Each pair and its two antithetic counterparts must be scaled together.
    # Use the same factor for both blocks and both directions in a quartet.
    parts = (Q[:, :b], Q[:, b:], Z[:, :c], Z[:, c:])
    weights = np.ones(8)
    centers = []
    for block in parts:
        center = np.median(block, axis=0)
        centers.append(center)
        lengths = np.linalg.norm(block - center, axis=1)
        typical = np.median(lengths)
        if typical > 0:
            peak = lengths.reshape(8, 4).max(axis=1)
            weights = np.minimum(weights, 3.0 * typical / np.maximum(peak, 1e-24))
    if np.all(weights == 1):
        return Q, Z, weights
    scale = weights.repeat(4)[:, None]
    x = [np.where(scale == 1, t, m + scale * (t - m)) for t, m in zip(parts, centers)]
    return np.c_[x[0], x[1]], np.c_[x[2], x[3]], weights


class RobustRepax(AdaptiveRepax):
    """Single-budget version. Requires the same probes as the original algorithm."""

    def __init__(self, Qanti, Zanti, Btime, Ctime):
        Q = np.asarray(Qanti, dtype=float)
        Z = np.asarray(Zanti, dtype=float)
        b, c = len(Btime), len(Ctime)
        if Q.shape != Z.shape or Q.shape != (32, b + c) or min(b, c) == 0:
            raise ValueError("Expected 32 paired probes and two nonempty blocks")
        raw_r = evidence(Q, Z, b)
        q, z, self.weights = _robust_probes(Q, Z, b, c)
        super().__init__(q, z, Btime, Ctime)
        self.radius = min(self.radius, raw_r)
        for g in self.state:
            g["limit"] = min(g["limit"], self.radius)

    @classmethod
    def from_original(cls, fit):
        raise ValueError("RobustRepax requires the raw Qanti and Zanti probes")
