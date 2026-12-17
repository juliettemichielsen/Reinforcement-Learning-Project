"""Draw the two doorway comparisons from their published CSVs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiments.extension.verify import ACTORS, TABLES, read, select

INK = "#132e41"
TEAL = "#007b72"
SLATE = "#62768b"


def panel(ax, labels, rows, cols):
    for i, (label, values) in enumerate(zip(labels, rows, strict=True)):
        y = len(labels) - 1 - i
        left, right = values
        ax.plot(sorted(values), [y, y], color="#c6d4d9", linewidth=3, zorder=1)
        for x, color, pos, align in [(left, SLATE, -1.7, "right"), (right, TEAL, 1.7, "left")]:
            ax.scatter(x, y, color=color, s=58, zorder=2)
            ax.text(x + pos, y, f"{x:.1f}", color=color, ha=align, va="center", fontsize=10)
    for color, name in zip((SLATE, TEAL), cols, strict=True):
        ax.scatter([], [], color=color, label=name)
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.01), ncol=2, frameon=False, handletextpad=0.1
    )
    ax.set_yticks(range(len(labels)), labels[::-1])
    ax.set(xlim=(30, 103), ylim=(-0.6, len(labels) - 0.4), xticks=range(40, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="x", color="#e6edef")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelcolor=INK)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    fig.subplots_adjust(left=0.13, right=0.975, top=0.73, bottom=0.18, wspace=0.32)
    fig.text(0.026, 0.9, "Doorway delivery at 24M steps", color=INK, size=15, weight="bold")
    fig.text(0.535, 0.9, "Coordination with five pushers", color=INK, size=15, weight="bold")
    table = select(read(f"{TABLES}/endpoints"), setting="doorway", budget="24", group="all")
    arms = ("res_contact", "residual", "mapush", "plain")
    results = {(r["arm"], r["split"]): float(r["delivery"]) for r in table}
    panel(
        axes[0],
        ["Contact residual", "Routed residual", "MAPush", "Plain MAPPO"],
        [(results[a, "heldout"], results[a, "test"]) for a in arms],
        ["Held-out", "Test"],
    )
    rows = select(read("recovery/by_pusher"), split="test", group="all")
    scores = {(r["actor"], r["arm"]): float(r["delivery"]) for r in rows}
    panel(
        axes[1],
        [a[-4:] for a in sorted(ACTORS)],
        [(scores[a, "rear"], scores[a, "ungated"]) for a in sorted(ACTORS)],
        ["Fixed rear boost", "Learned, no alarm required"],
    )
    fig.text(
        0.026,
        0.03,
        "Five training seeds per method share one pretrained pusher.",
        color=SLATE,
        size=10,
    )
    fig.text(
        0.535,
        0.03,
        "Test missions only. Each pusher has its own trained controller.",
        color=SLATE,
        size=10,
    )
    fig.savefig("results/extension/tables/doorway.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
