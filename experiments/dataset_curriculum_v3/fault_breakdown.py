"""Descriptive performance breakdown by assigned fault category."""

from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.dataset_curriculum_v3.evaluate_all import (
    MODELS, model_name
)

ROOT = Path("results/dataset_curriculum_v3")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

ARMS = ["natural", "matched", "forward", "reverse", "optimized"]

records = []


def category(faults):
    if faults == "healthy":
        return "healthy"

    if ";" in faults:
        return "multiple"

    return faults.split("|")[0]


for split in ("test", "heldout"):
    for robots, arm, seed in MODELS:
        name = model_name(robots, arm, seed)

        df = pd.read_csv(
            ROOT / split / name / "episodes.csv"
        )

        df = df[df.split == split].copy()
        df["fault_category"] = df.faults.map(category)
        df["capped_steps"] = df.steps_to_delivery.fillna(301)

        for fault, group in df.groupby("fault_category"):
            records.append({
                "split": split,
                "robots": robots,
                "arm": arm,
                "seed": seed,
                "fault_category": fault,
                "missions": group.id.nunique(),
                "episodes": len(group),
                "success_pct": 100 * group.delivered.mean(),
                "capped_steps": group.capped_steps.mean(),
            })

df = pd.DataFrame(records)

df.to_csv(
    ROOT / "fault_breakdown_per_seed.csv",
    index=False,
)

aggregate = (
    df.groupby([
        "split", "robots", "arm", "fault_category"
    ])[["success_pct", "capped_steps"]]
    .mean()
    .reset_index()
)

aggregate.to_csv(
    ROOT / "fault_breakdown.csv",
    index=False,
)

for split in ("test", "heldout"):
    sub = df[
        (df.split == split)
        & (df.fault_category != "healthy")
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5), sharey=True
    )

    for ax, robots in zip(axes, (4, 8)):
        table = (
            sub[sub.robots == robots]
            .groupby(["fault_category", "arm"])
            .success_pct.mean()
            .unstack()
            .reindex(columns=ARMS)
        )

        table.plot.bar(ax=ax)
        ax.set_title(f"{robots} robots")
        ax.set_xlabel("Assigned fault category")
        ax.set_ylabel("Delivery success (%)")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        f"{split.title()} performance by fault category"
    )

    fig.tight_layout()

    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"fault_breakdown_{split}.{ext}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

print(aggregate.round(3).to_string(index=False))
print("FAULT BREAKDOWN COMPLETE")
