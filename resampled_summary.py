"""Aggregate full runs of evaluate.py independently of archived scores."""

from pathlib import Path
import pandas as pd
from bootstrap import summary
from simulation import joint_summary
from sensitivity import summarize

root = Path(__file__).resolve().parent / "results"
tags = ["fr0", "fr1", "ett0", "ett1", "aq"]


def read(folder, names):
    df = pd.concat(
        [pd.read_csv(folder / (k + ".csv")) for k in names], ignore_index=True
    )
    return df.rename(columns={"domain": "dataset", "index": "date_index"})


if __name__ == "__main__":
    folder = root / "resampled_50"
    data = read(folder, tags)
    base = data.rename(columns={"dataset": "domain", "date_index": "index"})
    summary(base).to_csv(folder / "intervals.csv", index=False)
    part = data[data.method.isin(["Repax", "B0"])]
    joint_summary(part.rename(columns={"direction": "order"})).to_csv(
        folder / "joint.csv", index=False
    )
    idx = ["dataset", "date_index", "mask", "checkpoint", "method"]
    e = part.groupby(idx)[["energy_direct", "energy_order"]].mean().reset_index()
    e = e.rename(columns={"energy_direct": "direct", "energy_order": "order"}).assign(
        rate=0
    )
    summarize(e, True).to_csv(folder / "energy.csv", index=False)
    print("Wrote base intervals, joint scores and energy distances.")
    if all(
        (root / f"resampled_{rate}_subset" / (k + ".csv")).exists()
        for rate in (30, 50, 70)
        for k in tags[:4]
    ):
        rows = []
        for rate in (30, 50, 70):
            d = read(root / f"resampled_{rate}_subset", tags[:4])
            d = d[d.method.isin(["Repax", "B0"])]
            x = (
                d.groupby(idx)[["path", "cross"]]
                .mean()
                .rename(columns={"path": "direct", "cross": "order"})
            )
            x["es_bc"] = d.query("direction=='BC'").set_index(idx).joint_es
            x["es_cb"] = d.query("direction=='CB'").set_index(idx).joint_es
            rows.append(x.reset_index().assign(rate=rate))
        summarize(pd.concat(rows), False).to_csv(folder / "rates.csv", index=False)
        print("Wrote missing-rate summaries.")
