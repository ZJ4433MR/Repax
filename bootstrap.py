import numpy as np
import pandas as pd

cols = ["path", "cross", "ES_BC", "ES_CB", "CRPS_BC", "CRPS_CB"]


def weights(sub=False, factor=1, B=10000):
    rng = np.random.default_rng(20261209 if sub else 20261208)
    sizes = [30, 18, 16] if sub else [149, 90, 80]
    parts = [2, 2, 1] if sub else [6, 5, 4]
    W = []
    for k, n, l in zip(["fr", "ett", "aq"], sizes, parts):
        m = n // 4 if k == "aq" else n
        r = int(np.ceil(l * factor))
        w = np.zeros((B + 1, n))
        w[0] = 1
        for j in range(n // m):
            start = rng.integers(m, size=(B, (m + r - 1) // r))
            ix = (start[:, :, None] + np.arange(r)).reshape(B, -1)[:, :m] % m + j * m
            np.add.at(w[1:], (np.arange(B)[:, None], ix), 1)
        assert np.all(w.sum(1) == n)
        W.append(w / n)
    return W


def collapse(df):
    index = ["domain", "index", "checkpoint", "mask", "method"]
    assert not df.duplicated(index + ["direction"]).any()
    a = df.set_index(index + ["direction"])[["path", "cross", "ES", "CRPS"]].unstack()
    assert not a.isna().any().any()
    o = pd.DataFrame({k: a[k].mean(axis=1) for k in ["path", "cross"]})
    for k in ["ES", "CRPS"]:
        for j in ["BC", "CB"]:
            o[k + "_" + j] = a[k][j]
    return o.reset_index().groupby(["domain", "method", "index"])[cols].mean()


def compare(a, b):
    diff = a - b
    assert (b[:, 2:] > 0).all()
    diff[:, 2:] = a[:, 2:] / b[:, 2:] - 1
    return diff


def interval(x):
    return np.array([x[0], *np.quantile(x[1:], [0.025, 0.975], axis=0)])


def summary(df):
    t = collapse(df)
    out = []
    for sub in [False, True]:
        methods = (
            ["Independent"]
            if sub
            else sorted(set(df.method) - {"Independent", "Repax"})
        )
        for fac in [1] if sub else [1]:
            ws = weights(sub, fac)
            v = {}
            for m in ["Repax"] + methods:
                for k, w in zip(["fr", "ett", "aq"], ws):
                    x = t.loc[(k, m)].sort_index()
                    if sub:
                        x = x.loc[x.index % 5 == 0]
                    assert len(x) == w.shape[1]
                    v[k, m] = w @ x.to_numpy()
            for m in methods:
                parts = []
                for k in ["fr", "ett", "aq"]:
                    parts.append(compare(v[k, "Repax"], v[k, m]))
                for name, d in zip(
                    ["fr", "ett", "aq", "all", "csdi_only"],
                    parts + [np.mean(parts, 0), np.mean(parts[:2], 0)],
                ):
                    for col, (est, low, high) in zip(cols, interval(d).T):
                        out.append(
                            dict(
                                ref=m,
                                domain=name,
                                factor=fac,
                                metric=col,
                                estimate=est,
                                low=low,
                                high=high,
                            )
                        )
    return pd.DataFrame(out)
