"""Render throughput, contact and cost without collapsing them into a single score."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path("results/deadline")
NAMES = {
    "rear": "Rear boost",
    "radial": "Preserve direction",
    "strong": "Boost all nearby",
    "near": "Original switch",
    "clear": "Later handoff",
    "align": "Early alignment",
    "plain": "Plain MAPPO",
    "mapush": "MAPush adaptation",
    "residual": "Routed residual PPO",
    "res_contact": "Contact residual PPO",
    "gru8": "Earlier GRU (8M)",
    "script": "Scripted pusher",
    "dagger": "Original DAgger",
    "distill": "Contact DAgger",
}
INK, SOFT, TEAL, PALE, LINE = "#142d44", "#445e73", "#007d6a", "#aec4d6", "#dfe7ec"


def main():
    with (ROOT / "passage.csv").open() as f:
        data = {
            r["arm"]: {k: float(v) for k, v in r.items() if k not in ("arm", "group")}
            for r in csv.DictReader(f)
            if r["group"] == "all"
        }
    assert data.keys() == NAMES.keys()
    order = sorted(data, key=lambda k: -data[k]["delivered"])
    plt.rcParams.update({"pdf.fonttype": 42, "text.color": INK, "font.size": 11})
    fig = plt.figure(figsize=(13, 8.2))
    fig.text(
        0.035,
        0.927,
        "How often does the crate arrive without touching the wall?",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.035,
        0.879,
        "Eight robots    /    6,400 attempts per controller    /    20 reset seeds    /    Equal weight for four fault schedules",
        color=SOFT,
        fontsize=12,
    )
    for p, c, s in [
        (0.035, TEAL, "Delivered without crate–wall contact"),
        (0.36, PALE, "Delivered with contact"),
    ]:
        fig.add_artist(Rectangle((p, 0.817), 0.018, 0.019, color=c, transform=fig.transFigure))
        fig.text(p + 0.026, 0.818, s)
    ax = fig.add_axes([0.035, 0.143, 0.926, 0.626])
    ax.set_xlim(-57, 229)
    ax.set_ylim(13.65, -1.35)
    ax.axis("off")
    headings = [
        (-57, "Controller"),
        (0, "Delivery rate"),
        (107, "No touch"),
        (129, "Total"),
        (149, "By 200"),
        (171, "Wall steps"),
        (191, "Rate"),
        (215, "Effort"),
    ]
    for j, (x, title) in enumerate(headings):
        ax.text(
            x,
            -1,
            title,
            ha="left" if j < 2 else "center",
            va="center",
            size=10.6,
            weight="bold",
            color=SOFT,
        )
    for i, a in enumerate(order):
        d = data[a]
        if i % 2 == 0:
            ax.axhspan(i - 0.47, i + 0.47, color="#f2f6f8", zorder=-2)
        ax.text(
            -57,
            i,
            NAMES[a],
            va="center",
            size=11.2,
            weight="bold" if a in ("rear", "align") else "normal",
        )
        ax.barh(i, d["delivered"], color=PALE, height=0.46)
        ax.barh(i, d["no_contact_success"], color=TEAL, height=0.46)
        for (x, _), metric, fmt in zip(
            headings[2:],
            [
                "no_contact_success",
                "delivered",
                "by200",
                "touch_steps",
                "deliveries_per_1k",
                "drive_per_delivery",
            ],
            [".1f", ".1f", ".1f", ".1f", ".2f", ",.0f"],
            strict=True,
        ):
            top = d[metric] == (min if metric in ("touch_steps", "drive_per_delivery") else max)(
                r[metric] for r in data.values()
            )
            ax.text(
                x,
                i,
                format(d[metric], fmt) + ("%" if x < 170 else ""),
                ha="center",
                va="center",
                weight="bold" if top else "normal",
                color=TEAL if top else INK,
            )
    fig.text(
        0.035,
        0.102,
        "By 200 counts deliveries within 200 steps. Wall steps are the mean number of contact frames per attempt. Rate counts deliveries per 1,000 team steps.",
        color=SOFT,
        size=10.1,
    )
    fig.text(
        0.035,
        0.073,
        "Effort sums squared drive inputs across all attempts per delivery. Failures consume 300 steps. The simulator records overlap with any doorway post.",
        color=SOFT,
        size=10.1,
    )
    fig.text(
        0.035,
        0.044,
        "Exploratory doorway panel. One pretrained pusher for methods that reuse it. Each learned method cycles through five fits across reset seeds.",
        color=SOFT,
        size=10.1,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / ("passage." + suffix), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
