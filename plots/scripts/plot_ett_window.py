from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "axes.labelpad": 2,
        "savefig.facecolor": "white",
    }
)
INK = "#2e2d2d"
EDGES = ["#345f6c", "#9b5037"]
LINES = ["-", (0, (3.2, 1.2))]
GAP = "#E7EABA"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"


def load_window():
    rows = pd.read_csv(DATA / "ett0-window-quantiles.csv", float_precision="round_trip")
    if not np.array_equal(rows["hour"], np.arange(32)):
        raise ValueError("Expected hours 0 through 31")
    truth = rows["oil_temperature"].to_numpy()
    mask = rows["mask"].to_numpy()
    kept = np.flatnonzero(mask == 0)
    hidden = np.flatnonzero(mask > 0)
    if not np.array_equal(hidden, np.arange(13, 29)):
        raise ValueError("Unexpected temporal gap")

    curves = []
    for method in ("b0", "repax"):
        panel = []
        for order in ("bc", "cb"):
            columns = [f"{method}_{order}_{q}" for q in ("p05", "p50", "p95")]
            quantiles = rows.loc[hidden, columns].to_numpy().T
            if not np.isfinite(quantiles).all() or np.any(
                np.diff(quantiles, axis=0) < 0
            ):
                raise ValueError("Invalid ensemble quantiles")
            panel.append(quantiles)
        curves.append(panel)
    metrics = pd.read_csv(DATA.parent.parent / "results/example.csv")
    cross = metrics.set_index("method")["cross"]
    return truth, kept, hidden, mask, curves, cross


def add_axes(ax, truth, kept, hidden, mask, curves):
    t = np.arange(len(truth))
    ax.axvspan(hidden[0] - 0.5, hidden[-1] + 0.5, color=GAP, alpha=0.38, lw=0, zorder=0)
    split = np.flatnonzero(mask == 2)[0] - 0.5
    ax.axvline(split, color="#777952", lw=0.6, ls=(0, (1.6, 2.0)), zorder=1)
    obs = np.full(len(truth), np.nan)
    obs[kept] = truth[kept]
    hidden_truth = np.full(len(truth), np.nan)
    hidden_truth[hidden] = truth[hidden]
    ax.plot(t, obs, lw=1.15, color=INK, zorder=5)
    ax.plot(t, hidden_truth, lw=0.9, ls=(0, (1.0, 1.75)), color=INK, zorder=5)
    for (lo, med, hi), color, style in zip(curves, EDGES, LINES):
        ax.fill_between(hidden, lo, hi, facecolor=color, alpha=0.12, lw=0)
        ax.plot(hidden, med, color=color, ls=style, lw=1.12, zorder=4)
    ax.set_xlim(0, len(truth) - 1)
    ax.set_xticks([0, 6, 12, 20, 27, 31])
    ax.grid(axis="y", color="#d0d3d5", lw=0.4)
    ax.set_axisbelow(True)
    upper = ax.get_ylim()[1]
    ax.text(
        (hidden[0] + split) / 2,
        upper,
        "B",
        ha="center",
        va="top",
        color="#54583f",
        fontsize=7,
    )
    ax.text(
        (split + hidden[-1]) / 2,
        upper,
        "C",
        ha="center",
        va="top",
        color="#54583f",
        fontsize=7,
    )


def save(fig, path, png=True):
    fig.savefig(
        path.with_suffix(".pdf"), metadata={"Title": "ETTh1 held-out inference window"}
    )
    if png:
        fig.savefig(path.with_suffix(".png"), dpi=320)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    truth, kept, hidden, mask, curves, cross = load_window()
    bounds = np.r_[
        truth,
        curves[0][0].ravel(),
        curves[0][1].ravel(),
        curves[1][0].ravel(),
        curves[1][1].ravel(),
    ]
    margin = 0.065 * np.ptp(bounds)
    ylims = (bounds.min() - margin, bounds.max() + 1.6 * margin)

    marks = [
        Line2D([], [], color=INK, lw=1.1, label="Observed"),
        Line2D([], [], color=INK, lw=0.9, ls=(0, (1.0, 1.75)), label="Held-out truth"),
        Line2D([], [], color=EDGES[0], lw=1.2, ls=LINES[0], label=r"$B\to C$"),
        Line2D([], [], color=EDGES[1], lw=1.2, ls=LINES[1], label=r"$C\to B$"),
        Patch(facecolor=GAP, alpha=0.46, label="Masked window"),
    ]
    names = ("B0", "B0 + Repax")
    methods = ("B0", "Repax")
    fig, axes = plt.subplots(1, 2, figsize=(6.42, 2.64), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.25, top=0.76, wspace=0.10)
    fig.suptitle(
        "ETTh1 test window: before and after Repax",
        x=0.1,
        y=0.98,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.1,
        0.865,
        "14–15 Jan 2018  |  Oil temperature  |  128 draws per order",
        fontsize=7,
        color="#525658",
    )
    for ax, panel, title, name in zip(axes, curves, names, methods):
        ax.set_ylim(ylims)
        add_axes(ax, truth, kept, hidden, mask, panel)
        ax.set_title(title, loc="left", fontweight="bold", pad=4)
        ax.set_xlabel("Hour in window")
        value = cross[name]
        ax.text(
            0.985,
            0.055,
            rf"$10^6\,\widehat D_{{\rm ord}}={value:+.0f}$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.7,
            bbox=dict(boxstyle="round,pad=.25", fc="white", ec="#caccce", lw=0.4),
        )
    axes[0].set_ylabel("Oil temperature")
    fig.legend(
        handles=marks,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.047),
        fontsize=6.8,
        frameon=False,
        handlelength=1.45,
        columnspacing=1.1,
    )
    fig.text(
        0.1,
        0.013,
        "Bands: central 90% of draws. Joint discrepancy is a signed off-diagonal estimate.",
        fontsize=6,
        color="#525658",
    )
    save(fig, OUT / "ett0-062-real-comparison")


if __name__ == "__main__":
    main()
