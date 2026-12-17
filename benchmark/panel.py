import csv, hashlib, json, zipfile
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


plan = read(D / "mask_plan.json")


def mask(r, k, L, kind, rate=0.5):
    z = np.zeros((k, L), "b")
    if kind == 0:
        idx = r.permutation(k * L)[: round(k * L * rate)]
    if kind in (1, 2):
        length = round(L * rate)
        start = r.integers(L - length + 1)
        idx = np.arange(k * L).reshape(k, L)[:, start : start + length].T.flatten()
        if kind == 1:
            idx = r.permutation(idx)
    if kind == 3:
        idx = (
            np.arange(k * L)
            .reshape(k, L)[r.permutation(k)[: round(k * rate)]]
            .flatten()
        )
    z.flat[idx] = 2
    mid = (len(idx) // (2 * L)) * L if kind == 3 else len(idx) // 2
    z.flat[idx[:mid]] = 1
    return z


jobs = read(D / "schedule.json")["jobs"]
inputs = read(D / "inputs.json")


# Keep the original RNG namespace to reproduce the archived draw seeds.
def stream(*keys):
    return int(
        hashlib.sha256(
            "/".join(["confluence-main-v1", *map(str, keys)]).encode()
        ).hexdigest()[:15],
        16,
    )


def ident(j):
    return f"{j[5]}_{j[1]:03}_{j[4]}"


@lru_cache(None)
def data(k, src):

    src = Path(src)
    if sha(src) != inputs["data"][k]:
        raise ValueError(
            "Source hash differs from the manuscript snapshot: " + str(src)
        )
    L = 36 if k == "aq" else 32
    spans = sorted(set((r[1], r[2], r[3]) for r in jobs if r[0] == k))
    if k == "fr":
        names = [
            "NoDur",
            "Durbl",
            "Manuf",
            "Enrgy",
            "Chems",
            "BusEq",
            "Telcm",
            "Utils",
            "Shops",
            "Hlth",
            "Money",
            "Other",
        ]
        with zipfile.ZipFile(src) as z:
            lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
        ii = next(i for i, l in enumerate(lines) if "value weighted" in l.lower())
        rows = csv.reader(lines[ii + 1 :], skipinitialspace=True)
        assert next(r for r in rows if len(r) == 13)[1:] == names
        raw = []
        for r in rows:
            if not r or not r[0].isdigit():
                if raw:
                    break
                continue
            raw.append(r)
        dates = [r[0] for r in raw]
        x = np.array([r[1:] for r in raw], float)
        assert dates == sorted(set(dates))
        train = x[[1963 <= int(t[:4]) <= 2001 for t in dates]] / 100

        v = ((x / 100 - train.mean(0)) / train.std(0)).astype("f")
        a = next(i for i, t in enumerate(dates) if t[:4] == "1963")
        tr = np.lib.stride_tricks.sliding_window_view(v[a : a + len(train)], 32, axis=0)
    elif k == "ett":
        tab = pd.read_csv(src)
        dates = list(tab.date)
        x = tab.iloc[:, 1:].to_numpy()
        v = ((x - x[:8640].mean(0)) / x[:8640].std(0)).astype("f")
        tr = np.lib.stride_tricks.sliding_window_view(v[:8640], 32, axis=0)
    else:
        tab = pd.read_csv(src, index_col=0, parse_dates=True)
        dates = list(map(str, tab.index))
        non = tab[~tab.index.month.isin([3, 6, 9, 12])]
        p = dict(mu=non.mean().values, sd=non.std().values)
        v = ((tab.to_numpy() - p["mu"]) / p["sd"]).astype("f")
        tr = []
        L = 36
        for m in [5, 7, 8, 10, 11, 1, 2, 4]:
            ix = np.where(tab.index.month == m)[0]
            stop = len(ix) - (int(0.1 * len(ix)) if m in [2, 5, 8, 11] else 0)
            for i in range(0, stop - 35, 36):
                z = ix[i : i + 36]
                assert np.all(np.diff(z) == 1)
                tr.append(((tab.iloc[z].to_numpy() - p["mu"]) / p["sd"]).T)
        tr = np.nan_to_num(np.array(tr))
    out = []
    seen = set()
    for i, s, e in spans:
        a = dates.index(s)
        idx = set(range(a, a + L))
        assert i == len(out) and dates[a + L - 1] == e and not seen & idx
        seen.update(idx)
        out.append(v[a : a + L].T)
    assert k == "aq" or np.isfinite(out).all()

    return np.stack(out), tr


def panel(row, src, rate=50):
    k, i, s, e, m, t, ms, bs, *_ = row
    obs, tr = data(k, src)
    x = obs[i]
    u = mask(
        np.random.default_rng(ms),
        *x.shape,
        dict(random=0, gap=2, channel=3)[m],
        rate / 100,
    )
    u[~np.isfinite(x)] = -1
    assert all(np.any(u == a) for a in [0, 1, 2]), ident(row)
    ref = tr[np.random.default_rng(bs).integers(len(tr), size=512)]
    h = np.median(np.sqrt(((ref[:256] - ref[256:]) ** 2)[:, u > 0].sum(1)))
    assert h > 0 and np.isfinite(h)

    if rate == 50:
        mh, hh, missing = plan[f"{k}/{i}/{m}"]
        if hashlib.sha256(u.tobytes()).hexdigest() != mh or abs(h / hh - 1) > 1e-5:
            raise ValueError(ident(row))
    return np.nan_to_num(x), u, h
