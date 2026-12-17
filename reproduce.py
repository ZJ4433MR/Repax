"""Run from any directory. Uses only bundled scores and CPU computation."""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import argparse, hashlib
import numpy as np
import pandas as pd
from bootstrap import summary
from sensitivity import summarize
import simulation

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "scores"
OUT = ROOT / "results"


def read(name):
    return pd.read_csv(DATA / (name + ".csv.gz"), float_precision="round_trip")


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=0.00501)


def base():
    t = read("base")
    ci = summary(t)
    ci["unit"] = np.where(ci.metric.isin(["path", "cross"]), "1e-6", "fraction")
    ci.to_csv(OUT / "paired_intervals.csv", index=False)
    keys = ["domain", "index", "checkpoint", "mask"]
    paired = t[t.method.isin(["Repax", "B0"])]
    assert not paired.duplicated(keys + ["direction", "method"]).any()
    means = paired.groupby(["domain", "method"])[
        ["path", "cross", "ES", "CRPS", "cover", "width"]
    ].mean()
    means.to_csv(OUT / "dataset_means.csv")
    masks = paired.groupby(["domain", "mask", "method", "direction"])[
        ["path", "cross", "ES", "CRPS", "cover", "width"]
    ].mean()
    masks.to_csv(OUT / "mask_means.csv")
    change = 100 * (
        masks.xs("Repax", level="method") / masks.xs("B0", level="method") - 1
    )
    change.to_csv(OUT / "mask_changes.csv")
    csdi = means.loc[["ett", "fr"]].groupby("method").mean()[["path", "cross"]]
    csdi.T.rename(columns={"B0": "b0", "Repax": "repax"}).to_csv(
        OUT / "csdi.csv", index_label="metric"
    )
    paired.query("checkpoint=='ett0' and index==62 and mask=='gap'").groupby("method")[
        ["cross"]
    ].mean().to_csv(OUT / "example.csv")
    reductions = 100 * (1 - csdi.loc["Repax"] / csdi.loc["B0"])
    check(reductions, [45.80, 48.48])
    tab = ci.query("domain=='csdi_only' and ref=='B0'").set_index("metric")
    check(
        tab.loc[["ES_BC", "ES_CB", "CRPS_BC", "CRPS_CB"], "estimate"] * 100,
        [-0.746, -0.544, -0.706, -0.495],
    )
    bytask = paired.groupby(keys + ["method"])[["path", "cross"]].mean().unstack()
    delta = bytask.xs("Repax", axis=1, level=1) - bytask.xs("B0", axis=1, level=1)
    bounds = read("bounds").set_index(keys).loc[delta.index]
    assert len(delta) == 1674 and (delta < 0).all(axis=1).sum() == 1505
    assert (delta > 0).all(axis=1).sum() == 6 and bounds.changed.sum() == 338
    upper = bounds[["path_upper", "cross_upper"]].to_numpy()
    assert (upper < 0).all(axis=1).sum() == 1421
    assert (delta.to_numpy() <= upper + 1e-6).all()
    delta.to_csv(OUT / "task_changes.csv")
    joint = simulation.joint_summary(read("joint"))
    joint.to_csv(OUT / "joint_scores.csv", index=False)
    check(joint.query("dataset=='csdi'").percent, [-0.307, -0.354, -0.247, -0.280])
    for name in ["energy", "rate"]:
        tab = summarize(read(name), name == "energy")
        tab.to_csv(OUT / (name + ".csv"), index=False)
        if name == "energy":
            check(
                tab.query("mask=='all' and dataset=='csdi'").percent, [-33.78, -37.63]
            )
    check(
        tab.query("mask=='all' and dataset=='csdi' and metric=='direct'").percent,
        [-51.73, -46.02, -43.49],
    )
    print("Base: 1674 tasks. CSDI reductions (%)", reductions.round(2).to_dict())


def matrix():
    key = ["model", "dataset"]
    idx = key + ["run", "date_index", "mask"]
    rows = []
    for scope in ["full", "heldout", "other_windows", "external96"]:
        df = read(scope)
        assert not df.duplicated(idx).any()
        assert len(df) == (1554 if scope == "other_windows" else 7200)
        if scope != "other_windows":
            assert df.groupby(key + ["run"]).size().eq(24).all()
            assert df.groupby(key).size().eq(480).all()
        if scope == "heldout":
            held = df.set_index(idx).sort_index()
        if scope == "external96":
            for col in ["B0_Dord", "B0_RMSE", "Robust_Dord", "Robust_RMSE"]:
                np.testing.assert_allclose(
                    held[col], df.set_index(idx).sort_index()[col], atol=1e-7
                )
        grouped = df.groupby(key).mean(numeric_only=True)
        for col in df.filter(regex="_Dord$"):
            method = col[:-5]
            values = pd.DataFrame(
                {
                    m: 100 * (grouped[method + "_" + m] / grouped["B0_" + m] - 1)
                    for m in ["Dord", "RMSE"]
                }
            )
            rows.append(values.assign(method=method, scope=scope).reset_index())
        if scope == "full":
            per = df.groupby(key + ["run"]).mean(numeric_only=True)
            runs = pd.DataFrame(
                {
                    m: 100 * (per["Robust_" + m] - per["B0_" + m]) / grouped["B0_" + m]
                    for m in ["Dord", "RMSE"]
                }
            )
            assert (runs.Dord < 0).all()
            runs.to_csv(OUT / "seed_changes.csv")
    cells = pd.concat(rows, ignore_index=True)
    cells["both_lower"] = (cells.Dord < 0) & (cells.RMSE < 0)
    cells.to_csv(OUT / "cells.csv", index=False)
    agg = cells.groupby(["scope", "method"]).agg(
        Dord=("Dord", "mean"), RMSE=("RMSE", "mean"), both_lower=("both_lower", "sum")
    )
    agg.to_csv(OUT / "extended.csv")
    check(
        agg.loc["full"].loc[
            ["Base", "Adaptive", "Robust", "Robust192", "Robust384"], "Dord"
        ],
        [-66.15, -73.56, -79.36, -84, -86.34],
    )
    check(agg.loc[("full", "Robust")].iloc[:2], [-79.36, -0.37])
    check(agg.loc[("heldout", "Robust")].iloc[:2], [-79.14, -0.34])
    check(agg.loc[("other_windows", "Robust")].iloc[:2], [-75.75, -0.81])
    check(
        cells.query("scope=='full' and method=='Robust' and dataset!='icu'")[
            ["Dord", "RMSE"]
        ].mean(),
        [-81.70, -0.54],
    )
    print(agg.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable numerical checks")
    OUT.mkdir(exist_ok=True)
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != sha:
            raise ValueError("Checksum mismatch: " + name)
    timings = pd.read_csv(DATA / "timings.csv")
    timings["MiB"] = timings.peak_allocated_bytes / 2**20
    timings.groupby(["checkpoint", "method"]).agg(
        seconds=("seconds", "median"),
        MiB=("MiB", "max"),
        trajectories=("trajectories", "first"),
        steps=("steps", "first"),
    ).to_csv(OUT / "timings.csv")
    base()
    matrix()
    if not args.tables_only:
        simulation.run(OUT)
    print("PASS. Results in", OUT)
