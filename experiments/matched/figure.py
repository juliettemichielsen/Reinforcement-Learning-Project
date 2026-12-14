"""Show every seed, paired full-test changes, and comparable four-million-step markers."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/matched/tables")
LABEL = {
    "plain": "Plain MAPPO",
    "mapush": "MAPush transfer",
    "residual": "Residual PPO",
    "res_contact": "Residual + contact",
    "gru": "Our GRU",
    "ours": "Our handoff",
    "dagger": "DAgger",
    "distill": "DAgger + contact",
}


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def draw():
    curves = read("curves")
    data = {
        (r["setting"], r["arm"]): r
        for r in read("change")
        if r["split"] == "test" and r["group"] == "all"
    }
    ink = "#193344"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "font.size": 10,
            "axes.labelcolor": ink,
            "xtick.color": "#536a7a",
            "ytick.color": "#536a7a",
        }
    )
    figure = plt.figure(figsize=(12, 10.2), facecolor="white")
    figure.text(0.043, 0.95, "Do the extra four million steps help?", size=22, weight="bold")
    figure.text(
        0.043,
        0.913,
        "Each thin line is one training seed. The right column shows the paired change on all test missions.",
        size=11,
    )
    maxabs = max(3, max(abs(float(r[k])) for r in data.values() for k in ("low", "high")))
    lim = int(np.ceil(maxabs))
    h = 0.049
    for name, y in [("doorway", 0.825), ("corner", 0.390)]:
        title = "Doorway · 8 robots" if name == "doorway" else "Corner · 4 robots"
        figure.text(0.042, y + 0.037, title, weight="bold", size=13)
        for x, label in [
            (0.24, "DEVELOPMENT DELIVERY   0–100%"),
            (0.56, "TEST 12M"),
            (0.63, "TEST 16M"),
            (0.74, "TEST CHANGE   /   POINTS"),
        ]:
            figure.text(x, y + 0.038, label, fontsize=9, weight="bold", color="#516779")
        arms = [a for a in LABEL if (name, a) in data]
        for i, a in enumerate(arms):
            bottom = y - (i + 0.55) * h
            color = "#007563" if a in ("gru", "ours") else "#2a5487"
            figure.text(
                0.043,
                bottom + 0.015,
                LABEL[a],
                weight="bold" if a in ("gru", "ours") else "normal",
                color=color,
                size=11,
            )
            ax = figure.add_axes([0.24, bottom, 0.278, h * 0.9])
            ax.set_facecolor("#f4f7f9")
            block = [r for r in curves if r["setting"] == name and r["arm"] == a]
            array = np.array([float(r["delivery"]) for r in block]).reshape(5, 64)
            steps = np.array([float(r["steps"]) for r in block[:64]]) / 1e6
            ax.axvspan(12, 16, color="#e2f0ec")
            for series in array:
                ax.plot(steps, series, color=color, alpha=0.24, lw=0.7)
            ax.plot(steps, array.mean(0), color=color, lw=1.5)
            ax.set_xlim(0, 16.05)
            ax.set_ylim(0, 102)
            ax.set_xticks([0, 4, 8, 12, 16], ["0", "4M", "8M", "12M", "16M"])
            ax.set_yticks([])
            ax.tick_params(labelbottom=i == len(arms) - 1, length=0, labelsize=8)
            ax.spines[:].set_visible(False)
            r = data[name, a]
            for x, k in [(0.56, "at12"), (0.63, "at16")]:
                figure.text(x, bottom + 0.015, f"{float(r[k]):.1f}%", size=10)
            dx = figure.add_axes([0.725, bottom, 0.172, h * 0.9])
            dx.axvspan(-2, 2, color="#e2f0ec")
            dx.axvline(0, color="#afbfca", lw=0.85)
            low, high, delta = [float(r[k]) for k in ("low", "high", "delta")]
            dx.plot([low, high], [0, 0], color=color, lw=2)
            dx.scatter([delta], [0], s=28, color=color, zorder=3)
            dx.set_xlim(-lim, lim)
            dx.set_xticks([-lim, 0, lim], [f"−{lim}", "0", f"+{lim}"])
            dx.set_yticks([])
            dx.tick_params(labelbottom=i == len(arms) - 1, length=0, labelsize=8)
            dx.spines[:].set_visible(False)
            figure.text(0.92, bottom + 0.015, f"{delta:+.2f}", size=10, weight="bold", color=color)
    figure.text(
        0.043,
        0.067,
        "Intervals use five paired training seeds. Green shading marks 12–16M on the curves and ±2 points on the right.",
        size=10,
    )
    figure.text(
        0.043,
        0.041,
        "A sustained plateau also requires stable development windows at both endpoints. See the stability table for each check.",
        size=10,
    )
    figure.savefig(OUT / "comparison.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    draw()
