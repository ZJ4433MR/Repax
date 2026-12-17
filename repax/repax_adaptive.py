"""Adaptive radius and interpolation."""

import numpy as np
from .interface import Repax

# Fixed adaptive parameters.
CAP = 0.4
BASE = 0.085
SHAPE = 0.085
WEIGHT = 0.5


def _project(a, limit):
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a * np.minimum(1.0, limit / np.maximum(n, 1e-24))


class AdaptiveRepax:
    """Public drop-in estimator for uncalibrated sequential imputations."""

    def __init__(self, Qanti, Zanti, Btime, Ctime):
        fit = Repax(Qanti, Zanti, Btime, Ctime)
        self._setup(fit)

    def _setup(self, fit):
        proposal = fit.proposal
        self.radius = float(proposal.radius)
        self.state = []
        for g in proposal.original.state:
            # The independent sampling units are eight noise quartets, not 32 rows.
            d = (g["y"] - g["x"]).reshape(8, 4, -1).mean(1)
            avg = d.mean(0)
            noise = d.var(0, ddof=1).sum() / 8
            signal = np.sqrt(max(0.0, avg @ avg - noise))
            s = float(g["s"])
            limit = min(self.radius, CAP * s, np.hypot(BASE * s, signal))
            center, scale, M = g["maps"]["Integrated"]
            center = g["spec"] + WEIGHT * (center - g["spec"])
            scale = WEIGHT * scale + (1 - WEIGHT) * (2 / 3) * g["k"]
            self.state.append(
                dict(
                    limit=limit,
                    signal=signal,
                    scale=scale,
                    location=_project(center, limit),
                    shape=SHAPE * s,
                    spread=s,
                    m=g["m"].copy(),
                    wm=g["wm"].copy(),
                    sw=g["sw"],
                    E=g["E"].copy(),
                    M=WEIGHT * M,
                )
            )

    @classmethod
    def from_original(cls, fit):
        obj = cls.__new__(cls)
        obj._setup(fit)
        return obj

    def correct(self, order, first, second):
        if order not in ("BC", "CB"):
            raise ValueError("Expected BC or CB")
        g = self.state[int(order == "CB")]
        x = np.asarray(second, dtype=float)
        w = np.asarray(first, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(g["m"]):
            raise ValueError("Invalid second block")
        if w.ndim == 1:
            w = np.broadcast_to(w, (len(x), len(w)))
        if w.shape != (len(x), len(g["wm"])):
            raise ValueError("Invalid first block")
        if not np.isfinite(x).all() or not np.isfinite(w).all():
            raise ValueError("Non-finite values")
        response = ((w - g["wm"]) / g["sw"] @ g["E"]) @ g["M"]
        change = g["scale"] * (x - g["m"]) + response
        dx = _project(g["location"] + _project(change, g["shape"]), g["limit"])
        return np.c_[w, x + dx] if order == "BC" else np.c_[x + dx, w]
