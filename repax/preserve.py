import numpy as np
from .solver import JointCorrection


def evidence(q, z, nb):
    q = np.asarray(q, float)
    z = np.asarray(z, float)
    if q.shape != z.shape or q.ndim != 2 or q.shape[0] != 32 or not 0 < nb < q.shape[1]:
        raise ValueError("Need 8 paired quartets and nonempty blocks")
    if not (np.isfinite(q).all() and np.isfinite(z).all()):
        raise ValueError("nonfinite")
    y = np.c_[q[:, nb:], q[:, :nb]]

    # Sum opposite signs first. This also removes cancellation for exactly opposite outputs.
    def centers(x):
        x = x.reshape(8, 4, -1)
        return ((x[:, 0] + x[:, 2]) + (x[:, 1] + x[:, 3])) * 0.25

    d = centers(y) - centers(z)
    v = d.mean(0)
    r = np.linalg.norm(v)
    if r <= 64 * np.finfo(float).eps * max(
        np.linalg.norm(y), np.linalg.norm(z)
    ) / np.sqrt(32):
        r = 0.0
    return r


def clip(x, y, r):
    if r == 0:
        return x.copy()
    u = y - x
    norms = np.linalg.norm(u, axis=1)
    outside = norms > r
    if not outside.any():
        return y.copy()
    z = y.copy()
    z[outside] = x[outside] + u[outside] * (r / norms[outside])[:, None]
    return z


class Preserved:
    def __init__(self, q, z, Btime, Ctime):
        self.nb = len(Btime)
        self.radius = evidence(q, z, self.nb)
        self.original = JointCorrection(q, z, Btime, Ctime)

    def correct(self, order, first, second):
        y = self.original.correct(order, first, second)
        sl = slice(self.nb, None) if order == "BC" else slice(None, self.nb)
        y[:, sl] = clip(np.asarray(second, float), y[:, sl], self.radius)
        return y
