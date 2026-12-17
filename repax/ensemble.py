"""Combine independent correction fits for a single query."""

import numpy as np


class ProbeEnsemble:
    def __init__(self, models):
        self.models = tuple(models)
        if len(self.models) < 2 or len(set(map(id, self.models))) != len(self.models):
            raise ValueError("Use distinct fits for independent probe banks")
        dims = {tuple(len(g["wm"]) for g in m.state) for m in self.models}
        if len(dims) != 1:
            raise ValueError("Inconsistent block sizes")
        self.nb = next(iter(dims))[0]

    def correct(self, order, first, second):
        if order not in ("BC", "CB"):
            raise ValueError("Expected BC or CB")
        sl = slice(self.nb, None) if order == "BC" else slice(None, self.nb)
        out = [model.correct(order, first, second) for model in self.models]
        result = out[0].copy()
        result[:, sl] = np.mean([a[:, sl] for a in out], axis=0)
        return result
