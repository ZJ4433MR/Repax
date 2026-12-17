"""Extended evaluation. Individual points are seed-level paired changes."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
df = pd.read_csv(root.parent / "results/seed_changes.csv")
datasets = {
    "fr": "French12",
    "ett": "ETTh1",
    "aq": "AQI36",
    "icu": "ICU",
    "metr": "METR-LA",
}
models = {"csdi": "CSDI", "pristi": "PriSTI", "sssd": "SSSD-S4"}
labels = [models[m] + "   " + datasets[d] for m in models for d in datasets] + ["Mean"]
colors = ["#22667d", "#ac5c28", "#604a87"]
fig, axes = plt.subplots(1, 2, figsize=(8, 5.4), sharey=True, layout="constrained")
for ax, col, title in zip(
    axes, ["Dord", "RMSE"], ["(a) Between-order discrepancy", "(b) Prediction RMSE"]
):
    arr = [
        df.loc[(df.model == m) & (df.dataset == d), col].values
        for m in models
        for d in datasets
    ]
    arr.append(df.groupby("run")[col].mean().values)
    ax.axvline(0, c="#555555", lw=0.8, ls="--")
    for i, x in enumerate(arr):
        color = colors[i // 5] if i < 15 else "#111827"
        if i in [5, 10, 15]:
            ax.axhline(i - 0.5, c="#c2cbd0", lw=0.7)
        ax.boxplot(
            x,
            positions=[i],
            vert=False,
            widths=0.52,
            whis=(0, 100),
            manage_ticks=False,
            boxprops={"color": color},
            medianprops={"color": "black"},
        )
        ax.scatter(
            x,
            i + np.linspace(-0.19, 0.19, len(x)),
            color=color,
            s=5,
            alpha=0.62,
            edgecolors="none",
        )
        ax.text(
            1.015,
            i,
            f"{x.mean():+.2f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=8,
        )
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("Change from B0 (%)", fontsize=9)
    ax.tick_params(labelsize=8, length=0)
    ax.spines[["right", "left", "top"]].set_visible(False)
    ax.grid(axis="x", color="#dce3e8", lw=0.45)
axes[0].set_yticks(range(16), labels)
axes[0].set_ylim(15.7, -0.7)
fig.savefig(root / "output/repax-models.pdf", bbox_inches="tight")
