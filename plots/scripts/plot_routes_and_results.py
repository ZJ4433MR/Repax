from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"
GOLD = "#f4d69c"
LAVENDER = "#c9a5d0"
INK = "#212121"
GRAY = "#eeeeee"
GRID = "#cfcfcf"
SIGNALS = ["#27b5cd", "#008f95", "#e4a600"]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.2,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#686868",
        "axes.linewidth": 0.52,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
)


def export(fig, key):
    fig.savefig(OUT / f"{key}.pdf")
    fig.savefig(OUT / f"{key}.png", dpi=320)
    plt.close(fig)


def arrow(ax, x0, x1, y, color, outline=False):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            arrowstyle="simple,head_length=5,head_width=6,tail_width=2",
            linewidth=0.9 if outline else 0.4,
            edgecolor=color,
            facecolor="white" if outline else color,
            mutation_scale=1.0,
            shrinkA=0,
            shrinkB=0,
            zorder=6,
        )
    )


def tint(color, weight):
    return tuple(weight * v + 1 - weight for v in to_rgb(color))


def tile(ax, x, y, color, light=False):
    face = tint(color, 0.38) if light else color
    top = tint(face, 0.62)
    edge = tuple(0.76 * v for v in to_rgb(face))
    line = "#8d9a9f" if light else "#465257"
    w, h, dx, dy = 6.4, 2.25, 1.85, 1.42
    for poly, c in [
        (
            [
                (x, y + h),
                (x + dx, y + h + dy),
                (x + w + dx, y + h + dy),
                (x + w, y + h),
            ],
            top,
        ),
        (
            [
                (x + w, y),
                (x + w + dx, y + dy),
                (x + w + dx, y + h + dy),
                (x + w, y + h),
            ],
            edge,
        ),
        ([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], face),
    ]:
        ax.add_patch(
            Polygon(poly, closed=True, facecolor=c, edgecolor=line, lw=0.36, zorder=4)
        )


def asset_stack(ax, x, y, label):
    for offset, c in zip([4.7, 2.35, 0], SIGNALS):
        tile(ax, x, y + offset, c, light=label == "C")
    ax.text(
        x + 3.8,
        y - 1.0,
        label,
        ha="center",
        va="top",
        family="serif",
        weight="bold",
        fontsize=7.3,
    )


def route_figure():
    window = pd.read_csv(DATA / "ett1-observed-window.csv")
    if len(window) != 32:
        raise ValueError("The ETTh1 window must contain 32 hourly rows")
    x_tick = np.linspace(26, 65, 32)
    keep = (np.arange(32) < 13) | (np.arange(32) > 28)
    lines = window[["HUFL", "MUFL", "OT"]].to_numpy().T.copy()
    obs = lines[:, keep]
    lines = (lines - obs.min(1)[:, None]) / np.maximum(
        np.ptp(obs, axis=1)[:, None], 1e-9
    )
    fig, ax = plt.subplots(figsize=(6.50, 3.06))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.025)
    ax.set_xlim(0, 155)
    ax.set_ylim(0, 77)
    ax.axis("off")
    ax.text(
        25,
        74.2,
        "Same observed series",
        ha="left",
        va="center",
        family="serif",
        weight="bold",
        fontsize=8.4,
    )
    ax.text(
        94,
        74.2,
        "Completion route",
        ha="center",
        va="center",
        family="serif",
        weight="bold",
        fontsize=8.4,
    )
    ax.text(
        142,
        74.2,
        "Joint output",
        ha="center",
        va="center",
        family="serif",
        weight="bold",
        fontsize=8.4,
    )
    rows = [
        ("Direct", "Q", "#cd3a24", 56),
        ("B first", "P", "#1187b6", 32),
        ("C first", "R", "#7b459a", 8),
    ]
    for description, symbol, color, y in rows:
        ax.text(
            12.8,
            y + 6.1,
            description.replace("\\n", "\n"),
            ha="right",
            va="center",
            family="serif",
            color=color,
            weight="bold",
            fontsize=8.2,
        )
        for j, c in enumerate(SIGNALS):
            curve = np.where(keep, lines[j], np.nan)
            ax.plot(
                x_tick,
                y + 1.8 + (2 - j) * 4.15 + 2.63 * curve,
                color=c,
                lw=0.95,
                solid_capstyle="round",
            )
        ax.annotate(
            "",
            xy=(66.8, y + 0.15),
            xytext=(25.1, y + 0.15),
            arrowprops=dict(
                arrowstyle="-|>", color="#202020", lw=0.65, mutation_scale=7
            ),
        )
        ax.annotate(
            "",
            xy=(25.1, y + 13.6),
            xytext=(25.1, y + 0.15),
            arrowprops=dict(
                arrowstyle="-|>", color="#202020", lw=0.65, mutation_scale=7
            ),
        )
        ax.text(
            65,
            y - 0.9,
            "Time",
            ha="right",
            va="top",
            family="serif",
            weight="bold",
            fontsize=6.15,
        )
        x0, x1, x2 = np.interp([12.5, 20.5, 28.5], np.arange(32), x_tick)
        for label, l, r in [("B", x0, x1), ("C", x1, x2)]:
            focused = (
                symbol == "Q"
                or (symbol == "P" and label == "B")
                or (symbol == "R" and label == "C")
            )
            ax.add_patch(
                Rectangle(
                    (l, y + 0.8),
                    r - l,
                    11.6,
                    facecolor="none",
                    edgecolor=color,
                    ls="-" if focused else (0, (2, 2)),
                    lw=0.75 if focused else 0.6,
                    zorder=3,
                )
            )
            ax.text(
                (l + r) / 2,
                y + 13.65,
                label,
                ha="center",
                color=color,
                weight="bold",
                fontsize=6.8,
            )
        arrow(ax, 69, 77, y + 7, color, outline=True)
        if symbol == "Q":
            asset_stack(ax, 87, y + 4, "B")
            asset_stack(ax, 101, y + 4, "C")
            ax.text(
                98,
                y + 0.48,
                "Joint draw",
                ha="center",
                va="top",
                family="serif",
                weight="bold",
                fontsize=7,
            )
        else:
            first, second = ("B", "C") if symbol == "P" else ("C", "B")
            asset_stack(ax, 82, y + 4, first)
            arrow(ax, 94, 103, y + 7, color)
            asset_stack(ax, 106, y + 4, second)
            ax.text(
                86,
                y + 0.40,
                "Reveal",
                ha="center",
                va="top",
                family="serif",
                weight="bold",
                fontsize=6.7,
            )
            ax.text(
                110,
                y + 0.40,
                "Fill",
                ha="center",
                va="top",
                family="serif",
                weight="bold",
                fontsize=6.7,
            )
        arrow(ax, 119, 128, y + 7, color)
        asset_stack(ax, 132, y + 4, "B")
        asset_stack(ax, 142, y + 4, "C")
        ax.text(
            153.2,
            y + 8.0,
            rf"${symbol}$",
            ha="center",
            va="center",
            color=color,
            fontsize=8.0,
        )
    export(fig, "imputation-routes")


def source_rows(name):
    with (ROOT.parent / "results" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def configure(ax):
    ax.set_facecolor(GRAY)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(True, color=GRID, alpha=0.9, lw=0.48)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7, length=2.5, pad=2)


def data_by_metric(table, domain, keys):
    ordered = [table[domain, key] for key in keys]
    return -np.asarray(
        [[float(r[col]) for col in ("estimate", "high", "low")] for r in ordered]
    )


def bar_group(ax, labels, metrics, table, scale, numfmt):
    x = np.arange(len(metrics))
    for offset, color, domain, name in [
        (-0.19, GOLD, "fr", "French12"),
        (0.19, LAVENDER, "ett", "ETTh1"),
    ]:
        rows = data_by_metric(table, domain, metrics) * scale
        for i, (point, low, high) in enumerate(rows):
            assert 0 < low <= point <= high
            ax.bar(
                x[i] + offset,
                point,
                width=0.34,
                edgecolor="white",
                linewidth=0.35,
                color=color,
                label=name if i == 0 else None,
                zorder=2,
            )
            ax.errorbar(
                x[i] + offset,
                point,
                yerr=[[point - low], [high - point]],
                color="#48434b",
                capsize=2,
                elinewidth=0.7,
                capthick=0.65,
                fmt="none",
                zorder=3,
            )
            ax.annotate(
                numfmt(point),
                (x[i] + offset, high),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.1,
            )
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.54, len(x) - 0.46)


def summary_figure(intervals):
    table = {
        (r["domain"], r["metric"]): r
        for r in intervals
        if r["ref"] == "B0" and float(r["factor"]) == 1 and r["domain"] in ("fr", "ett")
    }
    fig, ax = plt.subplots(
        1, 2, figsize=(6.50, 2.38), gridspec_kw={"width_ratios": [1, 1.38]}
    )
    fig.subplots_adjust(left=0.09, right=0.982, bottom=0.235, top=0.87, wspace=0.34)
    for a in ax:
        configure(a)
    ax[0].set_title("Path disagreement", fontsize=8.3, pad=5)
    ax[1].set_title("Accuracy after true reveals", fontsize=8.3, pad=5)
    bar_group(
        ax[0],
        ["Vs. direct", "Between orders"],
        ["path", "cross"],
        table,
        1,
        lambda x: f"{x:,.0f}",
    )
    bar_group(
        ax[1],
        ["ES\nB → C", "ES\nC → B", "CRPS\nB → C", "CRPS\nC → B"],
        ["ES_BC", "ES_CB", "CRPS_BC", "CRPS_CB"],
        table,
        100,
        lambda x: f"{x:.2f}",
    )
    ax[0].set_ylabel(r"Reduction ($\times 10^{-6}$)")
    ax[1].set_ylabel("Score reduction (%)")
    ax[0].set_ylim(0, 1710)
    ax[1].set_ylim(0, 1.9)
    ax[0].set_yticks([0, 400, 800, 1200, 1600])
    ax[1].set_yticks([0, 0.4, 0.8, 1.2, 1.6])
    for a, loc in zip(ax, ("upper left", "upper right")):
        a.legend(
            loc=loc,
            fontsize=6.3,
            frameon=True,
            facecolor="#f2f2f2",
            edgecolor="#cbcbcb",
            handlelength=1.1,
            borderpad=0.4,
            handletextpad=0.4,
            labelspacing=0.25,
        )
    export(fig, "paired-results")


def cdf_figure(rows):
    fig, ax = plt.subplots(1, 2, figsize=(6.50, 2.39), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.986, bottom=0.225, top=0.88, wspace=0.22)
    datasets = [
        ("fr", "French12", "#733f89", "-"),
        ("ett", "ETTh1", "#c0617b", "--"),
        ("aq", "AQI36", "#d49416", "-."),
    ]
    tests = {
        (d, k): np.sort([float(r[k]) for r in rows if r["domain"] == d])
        for d, _, _, _ in datasets
        for k in ("path", "cross")
    }
    assert sum(tests[d, "path"].size for d, _, _, _ in datasets) == 1674
    assert sum(float(r["path"]) < 0 and float(r["cross"]) < 0 for r in rows) == 1505
    for a, k, title in zip(
        ax,
        ("path", "cross"),
        ("Sequential-to-direct discrepancy", "Between-order discrepancy"),
    ):
        configure(a)
        a.set_title(title, fontsize=8.2, pad=5)
        a.axvline(0, ls="--", lw=0.68, color="#666666", zorder=0)
        for d, name, c, line in datasets:
            x = tests[d, k]
            p = np.arange(1, x.size + 1) / x.size
            a.step(
                np.r_[-19000, x, 3600],
                np.r_[0, p, 1],
                where="post",
                lw=1.15,
                color=c,
                ls=line,
                label=name,
            )
            a.plot(
                0,
                np.searchsorted(x, 0, side="right") / x.size,
                "o",
                color=c,
                ms=2.4,
                zorder=3,
            )
        a.set_xscale("symlog", linthresh=100)
        a.set_xlim(-19000, 3600)
        a.set_xticks(
            [-10000, -1000, -100, 0, 100, 1000],
            ["−10,000", "−1,000", "−100", "0", "100", "1,000"],
        )
        a.set_ylim(0, 1.035)
        a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        a.set_xlabel(r"Repax minus B0 ($\times 10^{-6}$)")
    ax[0].set_ylabel("Cumulative fraction of tasks")
    ax[1].legend(
        loc="lower right",
        fontsize=6.4,
        frameon=True,
        facecolor="#f2f2f2",
        edgecolor="#cbcbcb",
        handlelength=2.0,
        borderpad=0.5,
    )
    export(fig, "task-discrepancy-cdf")


def main():
    OUT.mkdir(exist_ok=True)
    route_figure()
    summary_figure(source_rows("paired_intervals.csv"))
    cdf_figure(source_rows("task_changes.csv"))


if __name__ == "__main__":
    main()
