"""Plot the paired post-onset evidence from the frozen evaluation summaries."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiments.after_fault.benchmark import OUT

INK = "#142d40"
SLATE = "#566b7a"
BLUE = "#29629a"
GREEN = "#007766"
RUST = "#b64d2c"
ARMS = {
    "strong": "All nearby robots",
    "diagnose": "Opposition classifier",
    "snapshot": "Value, current state",
    "rear": "Fixed rear rule",
    "value": "Value, recent history",
}


def rows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def main():
    effects = {
        (r["condition"], r["first"]): [float(r[k]) for k in ("low", "difference", "high")]
        for r in rows("differences.csv")
        if r["population"] == "started"
        and r["second"] == "near"
        and r["metric"] == "delivery_interaction"
    }
    events = {r["arm"]: r for r in rows("transitions.csv") if r["condition"] == "adversarial"}
    plt.rcParams.update({"text.color": INK, "font.size": 11, "pdf.fonttype": 42})
    fig, (ax, counts) = plt.subplots(
        1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1.26, 1]}
    )
    fig.subplots_adjust(left=0.19, right=0.96, bottom=0.21, top=0.69, wspace=0.24)
    fig.text(
        0.035, 0.90, "Rear pushers recover more deliveries under opposition", size=19, weight="bold"
    )
    fig.text(
        0.035,
        0.836,
        "Eight robots at a doorway   /   Fault at step 55 or 85   /   Identical control until step 110   /   2,390 triggered starts per fault",
        color=SLATE,
    )
    for panel, title in zip(
        (ax, counts), ("Extra gain over healthy twins", "Deliveries under opposition"), strict=True
    ):
        panel.set_title(title, weight="bold", size=13, loc="left", pad=18, color=INK)
        panel.set(xlim=(-1.35, 6.95) if panel is ax else (-66, 190), ylim=(4.52, -0.52))
        panel.set_yticks(list(range(5)), labels=list(ARMS.values()) if panel is ax else [])
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=8, labelcolor=INK)
        panel.axhspan(2.51, 4.49, color="#f1f7f6", zorder=-1)
        panel.axvline(0, lw=1.1, color="#8d9ea6")
        panel.grid(axis="x", lw=0.6, color="#d8e1e5")
        panel.set_axisbelow(True)
    ax.set_xticks([0, 2, 4, 6], ["0", "+2", "+4", "+6"])
    counts.set_xticks([])
    ax.set_xlabel("Percentage points", color=SLATE, labelpad=6)
    for j, arm in enumerate(ARMS):
        for fault, c, delta, marker in (
            ("adversarial", GREEN, -0.15, "o"),
            ("frozen", BLUE, 0.15, "D"),
        ):
            lo, m, hi = effects[fault, arm]
            ax.errorbar(
                m,
                j + delta,
                xerr=[[m - lo], [hi - m]],
                fmt=marker,
                color=c,
                ms=6,
                elinewidth=1.8,
                capsize=3,
            )
            ax.text(
                hi + 0.15, j + delta, f"{m:+.2f}".replace("-", "−"), va="center", color=c, size=10
            )
        restored, lost = (int(events[arm][k]) for k in ("restored", "new_losses"))
        for v, c, align, dx in [(restored, GREEN, "left", 5), (-lost, RUST, "right", -5)]:
            counts.barh(j, v, height=0.42, color=c)
            counts.text(v + dx, j, str(abs(v)), ha=align, va="center", color=c, weight="bold")
    ax.legend(
        [Line2D([], [], color=GREEN, marker="o"), Line2D([], [], color=BLUE, marker="D")],
        ["Wrong-way drive", "Frozen drive"],
        loc="upper left",
        bbox_to_anchor=(0, 1.067),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        fontsize=10,
    )
    counts.legend(
        [Line2D([], [], color=RUST, lw=6), Line2D([], [], color=GREEN, lw=6)],
        ["New losses", "Restored deliveries"],
        loc="upper left",
        bbox_to_anchor=(0, 1.067),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        fontsize=10,
    )
    fig.text(
        0.035,
        0.065,
        "Left   Gain vs. no boost under a fault minus the same gain when healthy. Bars show 95% intervals across 24 paired reset seeds.",
        color=SLATE,
        size=10,
    )
    fig.text(
        0.035,
        0.027,
        "Right   Restored out of 457 deliveries lost to opposition. New losses out of 1,855 previously delivered under opposition.",
        color=SLATE,
        size=10,
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"recovery.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
