"""Evaluate one set of fresh paths given one, two or four calibration banks."""

import numpy as np
from . import Repax, AdaptiveRepax, RobustRepax, ProbeEnsemble
from .metrics import kernel, score


def compare(banks, Btime, Ctime, P, R, actual, truth, bandwidth, heldout=False):
    """Each bank is (Qanti, Zanti). P and R are both in B,C order.
    actual contains C given observed B followed by B given observed C.
    """
    if len(banks) not in (1, 2, 4):
        raise ValueError("Use 1, 2 or 4 independent banks")
    b, c = len(Btime), len(Ctime)
    n = len(P)
    if n not in (64, 128) or any(x.shape != (n, b + c) for x in (P, R, actual)):
        raise ValueError("Expected 64 or 128 rows of paired draws")
    if any(
        np.array_equal(q, other[0])
        for i, (q, _) in enumerate(banks)
        for other in banks[:i]
    ):
        raise ValueError("Duplicate probe bank")
    args = (*banks[0], Btime, Ctime)
    base = Repax(*args)
    fits = [RobustRepax(q, z, Btime, Ctime) for q, z in banks]
    models = {
        "B0": None,
        "Base": base,
        "Adaptive": AdaptiveRepax.from_original(base),
        "Robust": fits[0],
    }
    for k in (2, 4):
        if len(fits) >= k:
            models[f"Robust{96 * k}"] = ProbeEnsemble(fits[:k])
    folds = [np.arange(n)]
    if heldout:
        folds = [
            ((np.arange(n) - 16 * i) % n)[48:] for i in range(1 if n == 128 else 4)
        ]
    out = {}
    for method, model in models.items():
        paths = []
        for order, w, x, y, t in [
            ("BC", P[:, :b], P[:, b:], actual[:, :c], truth[:b]),
            ("CB", R[:, b:], R[:, :b], actual[:, c:], truth[b:]),
        ]:
            W = np.vstack((w, np.broadcast_to(t, w.shape)))
            X = np.vstack((x, y))
            if model is None:
                path = np.c_[W, X] if order == "BC" else np.c_[X, W]
            else:
                path = model.correct(order, W, X)
            paths.append(path)
        a, d = paths
        values = []
        for ids in folds:
            h = bandwidth
            discrepancy = (
                kernel(a[ids], a[ids], h)[0]
                + kernel(d[ids], d[ids], h)[0]
                - 2 * kernel(a[ids], d[ids], h)[0]
            )
            error = (
                score(a[ids + n, b:], truth[b:])[2]
                + score(d[ids + n, :b], truth[:b])[2]
            ) / 2
            values.append((discrepancy, error))
        out[method] = np.mean(values, axis=0)
    return out
