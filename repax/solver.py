"""Minimal inference entry point. Only current-query simulations enter the estimator.
Qanti columns B,C. Zanti columns refreshed C, refreshed B. Four-row groups
U,V,-U,-V with the first reveal supplied by row i XOR 1. Call correct()
with raw B0 samples for the second block, never the hidden truth.
"""

import numpy as np
from . import integrated


class JointCorrection:
    def __init__(self, Qanti, Zanti, Btime, Ctime, variant="Integrated"):
        q = np.asarray(Qanti, dtype=float)
        z = np.asarray(Zanti, dtype=float)
        b, c = np.asarray(Btime, dtype=int), np.asarray(Ctime, dtype=int)
        self.sizes = (len(b), len(c))
        self.variant = variant
        if (
            min(self.sizes) < 1
            or q.shape != (32, sum(self.sizes))
            or z.shape != q.shape
        ):
            raise ValueError(
                "Need 32 correctly ordered probe pairs and two nonempty blocks"
            )
        if (
            not np.isfinite(q).all()
            or not np.isfinite(z).all()
            or any(
                x.var(0).sum() <= 0
                for x in (
                    q[:, : len(b)],
                    q[:, len(b) :],
                    z[:, : len(c)],
                    z[:, len(c) :],
                )
            )
        ):
            raise ValueError("Probes must be finite with nonzero spread in both blocks")
        self.state, self.diagnostics = integrated.fit(q, z, b, c, [variant])
        self.evaluate = integrated.apply

    def correct(self, order, first, second):
        if order not in ("BC", "CB"):
            raise ValueError("Use BC or CB")
        j = int(order == "CB")
        u = np.asarray(first, dtype=float)
        x = np.asarray(second, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.sizes[1 - j]:
            raise ValueError("Second block dimension mismatch")
        if u.ndim == 1:
            u = np.broadcast_to(u, (len(x), len(u)))
        if (
            u.shape != (len(x), self.sizes[j])
            or not np.isfinite(u).all()
            or not np.isfinite(x).all()
        ):
            raise ValueError("First block size or finite value check failed")
        y = self.evaluate(self.state[j], x, u)[self.variant]
        return np.c_[u, y] if not j else np.c_[y, u]
