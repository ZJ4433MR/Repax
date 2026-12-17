"""Optional frozen-model evaluation. One process per device."""

import argparse, os, sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from benchmark.panel import D, inputs, jobs, panel, sha, stream
from benchmark.csdi import CSDI_base
from repax import Repax
from repax.bounds import certificate
from repax.metrics import kernel, score
from repax.solver import JointCorrection
from repax.preserve import clip
from simulation import energy, cross_variogram
from scipy.spatial.distance import cdist, pdist


def energy_components(x, y):
    distances = cdist(x, y)
    n = len(x)
    # Same-row direct/sequential noise is coupled. Omit those pairs as in the MMD estimator.
    return 2 * (distances.sum() - np.trace(distances)) / (n * (n - 1))


def discrepancies(q, p, r, h, use_energy):
    if use_energy:
        qq, pp, rr = (pdist(x).mean() for x in (q, p, r))
        return (
            (energy_components(p, q) + energy_components(r, q) - pp - rr) / 2 - qq,
            energy_components(p, r) - pp - rr,
        )
    qq, pp, rr = (kernel(x, x, h)[0] for x in (q, p, r))
    return (
        (pp + rr) / 2 + qq - kernel(p, q, h)[0] - kernel(r, q, h)[0],
        pp + rr - 2 * kernel(p, r, h)[0],
    )


def sample(model, x, cond):
    assert not model.training and cond.dtype == torch.bool
    obs = x.masked_fill(~cond, 0)
    side = model.get_side_info(model.tp.expand(len(x), -1), cond.float())
    z = torch.randn_like(obs)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        for t in reversed(range(50)):
            data = torch.stack((obs, z.masked_fill(cond, 0)), 1)
            eps = model.diffmodel(
                data, side, torch.full((1,), t, device=x.device)
            ).float()
            z = (z - model.beta[t] / np.sqrt(1 - model.alpha[t]) * eps) / np.sqrt(
                model.alpha_hat[t]
            )
            if t:
                z += np.sqrt(
                    (1 - model.alpha[t - 1]) / (1 - model.alpha[t]) * model.beta[t]
                ) * torch.randn_like(z)
    return torch.where(cond, obs, z)


def itp(x, cond):
    # Linear interpolation with nearest extrapolation and zero on entirely missing channels.
    t = torch.arange(x.size(-1), device=x.device).expand_as(x)
    l = torch.where(cond, t, -1).cummax(2).values
    r = torch.where(cond, t, 36).flip(2).cummin(2).values.flip(2)
    left = x.gather(2, l.clamp_min(0))
    right = x.gather(2, r.clamp_max(35))
    a = (t - l) / (r - l).clamp_min(1)
    return torch.where(
        l < 0,
        torch.where(r == 36, 0.0, right),
        torch.where(r == 36, left, left + (right - left) * a),
    )


@torch.no_grad()
def draw(model, x, cond, seed):
    torch.manual_seed(seed)
    x = x.masked_fill(~cond, 0.0)
    guide = itp(x, cond).unsqueeze(1)
    side = model.get_side_info(
        torch.arange(36, device=x.device).expand(len(x), -1).float(), cond
    )
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        y = model.impute(x, cond.float(), side, 1, guide)[:, 0]
    return torch.where(cond, x, y)


def noise(rows, tag, n, steps, shape, anti, device):
    a = []
    for j in rows:
        rng = torch.Generator(device=device).manual_seed(stream(j[8], tag))
        z = torch.randn(
            (steps, n // 2 if anti else n, *shape), generator=rng, device=device
        )
        if anti:
            v = z.view(steps, -1, 2, *shape)
            z = torch.cat((v, -v), 2).reshape(steps, n, *shape)
        a.append(z)
    return torch.stack(a, 1)


@torch.no_grad()
def batch(rows, fn, src, device, rate):

    j = rows[0]
    N, steps = j[9:11]
    b = len(rows)
    inputs = [panel(r, src, rate) for r in rows]
    X = torch.as_tensor(np.stack([x for x, u, h in inputs]), device=device)
    M = torch.as_tensor(np.stack([u for x, u, h in inputs]), device=device)
    out = [{} for r in rows]

    for anti, n in [(True, 32), (False, N)]:
        x = X.repeat_interleave(n, 0)
        m = M.repeat_interleave(n, 0)
        A = m == 0
        B = A | (m == 1)
        C = A | (m == 2)

        def draw(inp, vis, tag):
            z = noise(rows, tag, n, steps, x.shape[1:], anti, device)
            original = torch.randn_like
            count = 0

            def rnd(a, *args, **kw):
                nonlocal count
                assert a.shape == x.shape and count < steps
                y = z[count].reshape_as(a).clone()
                count += 1
                return y

            def sample(v):
                nonlocal count
                count = 0
                torch.randn_like = rnd
                try:
                    y = fn(v.masked_fill(~vis, 0), vis, 0)
                finally:
                    torch.randn_like = original
                assert (
                    count == steps
                    and torch.isfinite(y).all()
                    and torch.equal(y[vis], v[vis])
                )
                return y

            ret = sample(inp)
            return ret

        if anti:
            q = draw(x, A, "probe")
            sw = q[torch.arange(len(x), device=device) ^ 1]
            a = [q, draw(sw, B, "probe"), draw(sw, C, "probe")]
            if j[-1]:
                a.extend([draw(sw, B, "extraBC"), draw(sw, C, "extraCB")])
        else:
            parent = draw(x, A, "parent")
            a = [
                draw(x, A, "ref"),
                draw(parent, B, "ref"),
                draw(parent, C, "ref"),
                draw(x, B, "trueB"),
                draw(x, C, "trueC"),
            ]
        arr = torch.stack(a).reshape(len(a), b, n, -1).cpu().numpy()
        for ii, (obs, u, h) in enumerate(inputs):
            keep = np.r_[np.flatnonzero(u.ravel() == 1), np.flatnonzero(u.ravel() == 2)]
            nb = (u == 1).sum()
            take = lambda l: arr[l, ii][:, keep]
            duo = lambda l: np.c_[take(l)[:, nb:], take(l + 1)[:, :nb]]
            if anti:
                out[ii].update(Qanti=take(0), Zanti=duo(1))
                if j[-1]:
                    out[ii]["extra"] = duo(3)
            else:
                truth = obs.ravel()[keep]
                assert np.all(take(3)[:, :nb] == truth[:nb]) and np.all(
                    take(4)[:, nb:] == truth[nb:]
                )
                out[ii].update(
                    ref=take(0),
                    P=take(1),
                    R=take(2),
                    actual=duo(3),
                    truth=truth,
                    h=h,
                    L=u.shape[1],
                    Btime=np.nonzero(u == 1)[1],
                    Ctime=np.nonzero(u == 2)[1],
                    mask=u,
                )
    return out


def load_model(tag, device, upstream):
    if tag == "aq":
        if not upstream:
            raise ValueError("Specify --pristi with the upstream PriSTI directory")
        import yaml

        os.chdir(upstream)
        sys.path.insert(0, str(upstream))
        from main_model import PriSTI_aqi36

        cfg = yaml.safe_load(Path("config/base.yaml").read_text())
        cfg["diffusion"]["adj_file"] = "AQI36"
        model = PriSTI_aqi36(cfg, device).to(device)
        weights = Path("save/aqi36/model.pth")
        fn = lambda x, m, k: draw(model, x, m, k)
    else:
        cfg = dict(
            model=dict(
                timeemb=128,
                featureemb=16,
                is_unconditional=False,
                target_strategy="random",
            ),
            diffusion=dict(
                layers=4,
                channels=64,
                nheads=8,
                diffusion_embedding_dim=128,
                beta_start=0.0001,
                beta_end=0.5,
                num_steps=50,
                schedule="quad",
                is_linear=False,
            ),
        )
        model = CSDI_base(7 if tag.startswith("ett") else 12, cfg, device).to(device)
        model.tp = torch.arange(32, device=device).float()[None]
        weights = D / (tag + ".pt")
        fn = lambda x, m, k: sample(model, x, m)
    if sha(weights) != inputs["weights_expected"][tag]:
        raise ValueError("Unexpected weights")
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.eval().requires_grad_(False)
    return fn


def evaluate(row, d):
    q, z, b, c = [d[k] for k in ("Qanti", "Zanti", "Btime", "Ctime")]
    q, z = q.astype(float), z.astype(float)
    fit = Repax(q, z, b, c)
    methods = {"B0": None, "Repax": fit}
    for key in ["NoSpectrum", "NoWitness", "NoInteraction", "NoFeedback", "CheckRaw"]:
        methods[key] = JointCorrection(q, z, b, c, variant=key)
    if "extra" in d:
        methods["Independent"] = Repax(q, d["extra"], b, c)
    n = len(b)
    truth = d["truth"].astype(float)
    ref = d["ref"].astype(float)
    for key, model in methods.items():
        paths = []
        records = []
        for order, idx in [("BC", "P"), ("CB", "R")]:
            first, second, observed = (
                (slice(None, n), slice(n, None), slice(None, len(c)))
                if order == "BC"
                else (slice(n, None), slice(None, n), slice(len(c), None))
            )
            path = d[idx].astype(float)
            w = path[:, first]
            X = np.vstack([path[:, second], d["actual"][:, observed]])
            W = np.vstack([w, np.broadcast_to(truth[first], w.shape)])
            Y = X
            if model is not None:
                corrected = model.correct(order, W, X)
                np.testing.assert_array_equal(corrected[:, first], W)
                Y = corrected[:, second]
                if isinstance(model, JointCorrection):
                    Y = clip(X, Y, fit.proposal.radius)
            path[:, second] = Y[: len(w)]
            paths.append(path)
            pred = Y[len(w) :]
            es, crps, rmse = score(pred, truth[second])
            lo, hi = np.quantile(pred, [0.05, 0.95], axis=0)
            records.append(
                dict(
                    domain=row[0],
                    index=row[1],
                    mask=row[4],
                    checkpoint=row[5],
                    method=key,
                    direction=order,
                    ES=es,
                    CRPS=crps,
                    RMSE=rmse,
                    cover=np.mean((lo <= truth[second]) & (truth[second] <= hi)),
                    width=np.mean(hi - lo),
                    joint_es=energy(path, truth),
                    cross_vs=cross_variogram(path, truth, n),
                )
            )
        h = d["h"]
        if key == "Repax":
            P, R = d["P"].astype(float), d["R"].astype(float)
            upper = certificate(P, R, ref, paths[0] - P, paths[1] - R, h)[:, 1]
            for record in records:
                record.update(path_upper=upper[0], cross_upper=upper[1])
        ed, eo = discrepancies(ref, *paths, h, True)
        for record, path in zip(records, paths):
            record.update(energy_direct=ed, energy_order=eo)
            record.update(
                path=kernel(ref, ref, h)[0]
                + kernel(path, path, h)[0]
                - 2 * kernel(path, ref, h)[0],
                cross=discrepancies(ref, *paths, h, False)[1],
            )
            yield record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=sorted(inputs["weights_expected"]))
    parser.add_argument("source", type=Path)
    parser.add_argument("--pristi", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rate", type=int, choices=[30, 50, 70], default=50)
    parser.add_argument("--rate-subset", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    src = args.source.resolve()
    subset = args.rate_subset or args.rate != 50
    if subset and args.tag == "aq":
        parser.error("Rate analysis uses CSDI only")
    selected = [j for j in jobs if j[5] == args.tag and (not subset or j[1] % 10 == 0)]
    if subset:
        selected = [j[:-1] + [False] for j in selected]
    fn = load_model(
        args.tag, args.device, args.pristi.resolve() if args.pristi else None
    )
    out = (
        D.parent
        / "results"
        / ("resampled_" + str(args.rate) + ("_subset" if subset else ""))
    )
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for extra in [False, True]:
        group = [j for j in selected[: args.limit] if j[-1] == extra]
        for i in range(0, len(group), 2):
            rows = group[i : i + 2]
            for row, d in zip(rows, batch(rows, fn, src, args.device, args.rate)):
                records.extend(evaluate(row, d))
                print(args.tag, row[1], row[4], flush=True)
    pd.DataFrame(records).to_csv(
        out / (args.tag + ("_preview" if args.limit else "") + ".csv"), index=False
    )
