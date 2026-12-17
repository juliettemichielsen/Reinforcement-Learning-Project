"""Static overview of four fixed dev curves. Other methods are in the interactive plot."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.longrun.base import ROOT


def main():
    out = ROOT / "tables"
    with (out / "curves.csv").open() as f:
        records = list(csv.DictReader(f))
    ink = "#1b343f"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": "#526873",
            "ytick.color": "#526873",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), layout=None)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.79, bottom=0.15, wspace=0.13, hspace=0.48)
    fig.text(0.075, 0.929, "How much changes after 2 million steps?", fontsize=21, weight="bold")
    fig.text(
        0.075,
        0.875,
        "Development delivery (%)     /     Five training seeds     /     32 checkpoints per run",
        fontsize=12,
        color="#49626d",
    )
    for ax, (n, a, title, color) in zip(
        axes.flat,
        [
            ("doorway", "plain", "Doorway  ·  20-epoch MAPPO", "#925119"),
            ("corner", "plain", "Corner  ·  20-epoch MAPPO", "#925119"),
            ("doorway", "gru", "Doorway  ·  GRU recovery", "#00776e"),
            ("corner", "dagger", "Corner  ·  DAgger", "#00776e"),
        ],
        strict=True,
    ):
        d = [r for r in records if r["setting"] == n and r["arm"] == a]
        y = np.array([float(r["delivery"]) for r in d]).reshape(5, 32)
        x = np.array([float(r["steps"]) for r in d[:32]]) / 1e6
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=10)
        ax.axvspan(6, 7, color="#f5ecdf")
        ax.axvspan(7, 8, color="#e4f1ed")
        for line in y:
            ax.plot(x, line, linewidth=1, color=color, alpha=0.29)
        ax.plot(x, y.mean(0), color=color, linewidth=2.2)
        ax.scatter(x[7::8], y.mean(0)[7::8], s=26, color=color, zorder=5, edgecolor="white", lw=0.6)
        ax.set_xticks([0, 2, 4, 6, 8], ["0", "2M", "4M", "6M", "8M"])
        ax.set_xlim(0, 8.07)
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4e7", linewidth=0.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    fig.text(
        0.075,
        0.052,
        "Thin lines show individual seeds. Bold lines show their mean. Shading marks the two windows used for the stability test.",
        fontsize=10,
        color="#49626d",
    )
    fig.savefig(out / "curves.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
