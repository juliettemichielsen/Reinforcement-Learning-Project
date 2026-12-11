"""Generate figures for the dataset curriculum study."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("results/dataset_curriculum")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

ARMS = ["forward", "reverse", "matched", "natural"]

LABELS = {
    "forward": "Forward curriculum",
    "reverse": "Reverse curriculum",
    "matched": "Matched random",
    "natural": "Natural sampling",
}

COLORS = {
    "forward": "#2563eb",
    "reverse": "#dc2626",
    "matched": "#059669",
    "natural": "#64748b",
}

CONFIGS = [
    ("open", 4),
    ("open", 8),
    ("doorway", 4),
    ("doorway", 8),
]

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.2,
    "figure.dpi": 150,
})

final = pd.read_csv(ROOT / "final_metrics.csv")
stages = pd.read_csv(ROOT / "stage_metrics.csv")
effects = pd.read_csv(ROOT / "paired_effects.csv")
exposure = pd.read_csv(ROOT / "fault_exposure.csv")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf",
                bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}")


def grouped_bars(df, configs, metric, ylabel, title, name):
    fig, ax = plt.subplots(figsize=(11, 5))

    x = np.arange(len(configs))
    width = 0.19

    for i, arm in enumerate(ARMS):
        means, errors = [], []

        for env, robots in configs:
            v = df[
                df.env.eq(env)
                & df.robots.eq(robots)
                & df.arm.eq(arm)
            ][metric]

            means.append(v.mean())
            errors.append(v.std(ddof=1))

        ax.bar(
            x + (i - 1.5) * width,
            means,
            width,
            yerr=errors,
            capsize=3,
            color=COLORS[arm],
            label=LABELS[arm],
            alpha=0.9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([
        f"{env.title()}\n{robots} robots"
        for env, robots in configs
    ])

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=2)
    save(fig, name)


# 1. Test success
grouped_bars(
    final[final.split.eq("test")],
    CONFIGS,
    "success_pct",
    "Delivery success (%)",
    "Test performance by training strategy",
    "01_test_success",
)

# 2. Held-out success
grouped_bars(
    final[final.split.eq("heldout")],
    [("doorway", 4), ("doorway", 8)],
    "success_pct",
    "Delivery success (%)",
    "Generalization to held-out doorway missions",
    "02_heldout_success",
)

# 3. Fault-induced performance loss
grouped_bars(
    final[final.split.eq("test")],
    CONFIGS,
    "fault_cost_pp",
    "Fault-induced success loss (pp)",
    "Fault cost relative to matched healthy missions",
    "03_fault_cost",
)

# 4. Actual training exposure
grouped_bars(
    exposure,
    CONFIGS,
    "actual_faulty_pct",
    "Faulty-agent experience (%)",
    "Realized fault exposure during training",
    "04_training_exposure",
)


def learning_curves(metric, ylabel, title, name):
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8), sharex=True
    )

    for ax, (env, robots) in zip(axes.flat, CONFIGS):
        for arm in ARMS[:3]:
            sub = stages[
                stages.env.eq(env)
                & stages.robots.eq(robots)
                & stages.arm.eq(arm)
            ]

            g = sub.groupby("stage")[metric]
            m = g.mean()
            sd = g.std()

            x = m.index.to_numpy() * 25

            ax.plot(
                x, m.to_numpy(),
                marker="o",
                linewidth=2,
                color=COLORS[arm],
                label=LABELS[arm],
            )

            ax.fill_between(
                x,
                (m - sd).to_numpy(),
                (m + sd).to_numpy(),
                color=COLORS[arm],
                alpha=0.12,
            )

        ax.set_title(f"{env.title()} — {robots} robots")
        ax.set_xticks([25, 50, 75, 100])
        ax.set_xlabel("Training completed (%)")
        ax.set_ylabel(ylabel)

    axes[0, 0].legend(fontsize=9)
    fig.suptitle(title, fontsize=15)

    save(fig, name)


# 5. Faulty learning curves
learning_curves(
    "faulty_pct",
    "Faulty mission success (%)",
    "Fault tolerance throughout training",
    "05_faulty_learning_curves",
)

# 6. Healthy learning curves
learning_curves(
    "healthy_pct",
    "Healthy mission success (%)",
    "Nominal performance throughout training",
    "06_healthy_learning_curves",
)

# 7. Training schedules
fig, ax = plt.subplots(figsize=(9, 5))

for arm in ARMS[:3]:
    m = (
        stages[stages.arm.eq(arm)]
        .groupby("stage")["scheduled_fault_pct"]
        .mean()
    )

    ax.stairs(
        m.to_numpy(),
        [0, 25, 50, 75, 100],
        linewidth=2.5,
        color=COLORS[arm],
        label=LABELS[arm],
        baseline=None,
    )

ax.set_xlabel("Training completed (%)")
ax.set_ylabel("Faulty training missions (%)")
ax.set_ylim(0, 100)
ax.set_title("Controlled fault exposure schedules")
ax.legend()

save(fig, "07_curriculum_schedules")

# 8. Paired effects with confidence intervals
comparisons = [
    "forward_vs_reverse",
    "forward_vs_matched",
    "reverse_vs_matched",
    "matched_vs_natural",
]

fig, axes = plt.subplots(
    2, 2, figsize=(13, 9), sharex=True
)

for ax, comparison in zip(axes.flat, comparisons):
    sub = effects[
        effects.metric.eq("success_pct")
        & effects.comparison.eq(comparison)
    ].copy()

    sub["label"] = (
        sub["split"].str.title()
        + " / "
        + sub["env"].str.title()
        + " / "
        + sub["robots"].astype(str)
        + " robots"
    )

    y = np.arange(len(sub))
    mean = sub["mean_effect"].to_numpy()

    ax.errorbar(
        mean,
        y,
        xerr=[
            mean - sub["ci_low"].to_numpy(),
            sub["ci_high"].to_numpy() - mean,
        ],
        fmt="o",
        capsize=4,
        color="#334155",
    )

    ax.axvline(0, linestyle="--", color="black")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"])
    ax.set_title(comparison.replace("_", " ").title())
    ax.set_xlabel("Paired success difference (pp)")
    ax.invert_yaxis()

fig.suptitle(
    "Paired effects across three training seeds\n"
    "Unadjusted 95% confidence intervals",
    fontsize=15,
)

save(fig, "08_paired_effects")

print("\nAll figures generated.")
