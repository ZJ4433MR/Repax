from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GRAY = "#CFD6E8"
BLUE = "#B1E0EF"
INK = "#2e2d2d"
BLUE_INK = "#315766"
LABELS = ("From direct imputation", "Between reveal orders")

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#454545",
        "axes.linewidth": 0.55,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "legend.frameon": False,
    }
)


def bars(ax, before_after, compact=False):
    font = 5.65 if compact else 7.8
    for y, label, (before, after) in zip([1, 0], LABELS, before_after):
        reduced = 100 * after / before
        ax.text(
            0, y + 0.33, label, va="center", ha="left", fontsize=font, fontweight="bold"
        )
        ax.barh(y + 0.12, 100, height=0.13, color=GRAY, edgecolor="#8A98AA", lw=0.46)
        ax.barh(y - 0.07, reduced, height=0.13, color=BLUE, edgecolor=BLUE_INK, lw=0.54)
        ax.text(
            reduced + 2.5,
            y - 0.07,
            f"\u2212{100 - reduced:.2f}%",
            va="center",
            color=BLUE_INK,
            fontweight="bold",
            fontsize=font + 0.2,
        )
    ax.set_ylim(-0.26, 1.53)
    ax.set_xlim(0, 104)
    ax.set_yticks([])
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="x", labelsize=font - 0.45, pad=1.6)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", lw=0.35, color="#CCD1D2")
    ax.set_axisbelow(True)
    ax.set_xlabel("Relative discrepancy (B0 = 100)", fontsize=font - 0.25, labelpad=2)


def build_inset(destination):
    with (DATA.parent.parent / "results/csdi.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = {row["metric"]: row for row in csv.DictReader(stream)}
    pair = np.array(
        [
            [float(rows[metric][key]) for key in ("b0", "repax")]
            for metric in ("path", "cross")
        ]
    )
    marks = [
        Patch(facecolor=GRAY, edgecolor="#8A98AA", label="B0"),
        Patch(facecolor=BLUE, edgecolor=BLUE_INK, label="B0 + Repax"),
    ]
    fig, ax = plt.subplots(figsize=(48.0 / 25.4, 34.6 / 25.4))
    fig.subplots_adjust(left=0.115, right=0.965, bottom=0.24, top=0.80)
    bars(ax, pair, compact=True)
    fig.legend(
        handles=marks,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=2,
        fontsize=5.55,
        handlelength=0.85,
        columnspacing=0.8,
    )
    fig.savefig(destination)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    build_inset(parser.parse_args().destination)
