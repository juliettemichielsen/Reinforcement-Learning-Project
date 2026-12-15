from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("results/dataset_curriculum_v3")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

ARMS = ["natural", "matched", "forward", "reverse", "optimized"]

LABELS = [a.capitalize() for a in ARMS]

df = pd.read_csv(ROOT / "selected" / "overall.csv")
effects = pd.read_csv(ROOT / "selected" / "paired_effects.csv")
selection = pd.read_csv(ROOT / "selected_checkpoints.csv")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150
})


def save(fig, name):
    fig.tight_layout()

    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{name}.{ext}",
            bbox_inches="tight"
        )

    plt.close(fig)


# 1–2: Final versus selected success.
for split in ("test", "heldout"):
    sub = df[df["split"] == split]

    final = (
        sub[sub.checkpoint == "final"]
        .set_index("arm")
        .loc[ARMS, "faulty_pct"]
    )

    selected = (
        sub[sub.checkpoint == "selected"]
        .set_index("arm")
        .loc[ARMS, "faulty_pct"]
    )

    x = np.arange(len(ARMS))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        x - width/2, final, width,
        label="Final checkpoint",
        color="#94a3b8"
    )

    ax.bar(
        x + width/2, selected, width,
        label="Development-selected checkpoint",
        color="#2563eb"
    )

    for i, (a, b) in enumerate(zip(final, selected)):
        ax.text(
            i + width/2, b + 0.6,
            f"+{b-a:.1f}",
            ha="center", fontsize=9
        )

    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Faulty mission success (%)")
    ax.set_title(
        f"Checkpoint Selection: {split.capitalize()} Performance"
    )

    ax.set_ylim(0, max(selected.max(), final.max()) * 1.2)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save(fig, f"selected_{split}_success")


# 3: Selected checkpoint distribution.
counts = (
    selection["round"]
    .value_counts()
    .reindex(range(0, 801, 50), fill_value=0)
    .sort_index()
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    counts.index, counts.values,
    width=36, color="#2563eb"
)

ax.axvline(
    800, color="#dc2626",
    linestyle="--", label="Final checkpoint"
)

ax.axvline(
    selection["round"].median(),
    color="#059669", linestyle=":",
    label="Median selected round"
)

ax.set_xlabel("Selected training round")
ax.set_ylabel("Number of policies")
ax.set_title("Development-Based Checkpoint Selection")
ax.set_xticks(range(0, 801, 100))
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "selected_checkpoint_distribution")


# 4: Paired success effects.
sub = effects[
    (effects.scope == "pooled")
    & (effects.metric == "faulty_pct")
].copy()

order = ARMS + ["all_methods"]

fig, ax = plt.subplots(figsize=(10, 6))

for split, offset, color in [
    ("test", -0.13, "#2563eb"),
    ("heldout", 0.13, "#059669")
]:
    s = (
        sub[sub.split == split]
        .set_index("arm")
        .loc[order]
    )

    y = np.arange(len(order)) + offset

    ax.errorbar(
        s.mean_change,
        y,
        xerr=[
            s.mean_change - s.ci_low,
            s.ci_high - s.mean_change
        ],
        fmt="o",
        capsize=4,
        color=color,
        label=split.capitalize()
    )

ax.axvline(0, color="black", linestyle="--")
ax.set_yticks(
    np.arange(len(order)),
    LABELS + ["All methods"]
)

ax.invert_yaxis()
ax.set_xlabel("Selected − final success (percentage points)")
ax.set_title("Paired Checkpoint Effects with 95% Confidence Intervals")
ax.legend()
ax.grid(axis="x", alpha=0.2)

save(fig, "selected_paired_effects")

print("ALL FOUR CHECKPOINT FIGURES GENERATED")
