"""Final publication figures for dataset curriculum V3."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/dataset_curriculum_v3")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

ARMS = ["natural", "matched", "forward", "reverse", "optimized"]

LABELS = {
    "natural": "Natural",
    "matched": "Matched",
    "forward": "Forward",
    "reverse": "Reverse",
    "optimized": "Optimized",
}

COLORS = {
    "natural": "#64748b",
    "matched": "#2563eb",
    "forward": "#f59e0b",
    "reverse": "#16a34a",
    "optimized": "#9333ea",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

df = pd.read_csv(ROOT / "per_seed_metrics.csv")
effects = pd.read_csv(ROOT / "all_statistical_comparisons.csv")
exposure = pd.read_csv(ROOT / "training_fault_exposure.csv")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved:", name)


def ci(values):
    values = np.asarray(values, dtype=float)
    return (
        stats.t.ppf(0.975, len(values)-1)
        * values.std(ddof=1)
        / np.sqrt(len(values))
    )


# 1. Actual curriculum schedules.
fig, ax = plt.subplots(figsize=(9, 5))

for arm in ARMS:
    sub = exposure[exposure.arm == arm]
    means = sub.groupby("stage").faulty_pct.mean()

    ax.stairs(
        means.values,
        [0, 200, 400, 600, 800],
        label=LABELS[arm],
        color=COLORS[arm],
        linewidth=2.5,
    )

ax.set_xlabel("Training iteration")
ax.set_ylabel("Faulty training missions (%)")
ax.set_title("Training fault-exposure schedules")
ax.set_ylim(0, 105)
ax.legend(ncol=2)
ax.grid(axis="y", alpha=0.2)
save(fig, "01_curriculum_schedules")


# Grouped means, confidence intervals and seed observations.
def grouped_plot(split, metric, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sub = df[df.split == split]

    width = 0.35
    x = np.arange(len(ARMS))

    for j, robots in enumerate((4, 8)):
        offset = (j - 0.5) * width
        color = ["#60a5fa", "#1e3a8a"][j]

        groups = [
            sub[
                (sub.robots == robots)
                & (sub.arm == arm)
            ][metric].to_numpy()
            for arm in ARMS
        ]

        means = [g.mean() for g in groups]
        errors = [ci(g) for g in groups]

        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=errors,
            capsize=4,
            color=color,
            alpha=0.85,
            label=f"{robots} robots",
        )

        for i, g in enumerate(groups):
            jitter = np.linspace(-0.09, 0.09, len(g))

            ax.scatter(
                x[i] + offset + jitter,
                g,
                s=14,
                color="black",
                alpha=0.65,
                zorder=4,
            )

    ax.set_xticks(x, [LABELS[a] for a in ARMS])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save(fig, filename)


# 2. Test success.
grouped_plot(
    "test",
    "faulty_pct",
    "Faulty mission success (%)",
    "Faulty test mission performance",
    "02_test_success",
)

# 3. Held-out success.
grouped_plot(
    "heldout",
    "faulty_pct",
    "Faulty mission success (%)",
    "Generalization to held-out faulty missions",
    "03_heldout_success",
)

# 4. Test fault penalty.
grouped_plot(
    "test",
    "fault_cost_pp",
    "Fault-induced success penalty (pp)",
    "Fault tolerance by training method and team size",
    "04_test_fault_penalty",
)

# 5. Held-out fault penalty.
grouped_plot(
    "heldout",
    "fault_cost_pp",
    "Fault-induced success penalty (pp)",
    "Fault tolerance on held-out missions",
    "05_heldout_fault_penalty",
)

# 6. Delivery efficiency.
grouped_plot(
    "test",
    "faulty_capped_steps",
    "Mean capped delivery steps",
    "Delivery efficiency under faults",
    "06_delivery_efficiency",
)


# 7. Curriculum comparison forest plot.
fig, ax = plt.subplots(figsize=(10, 6))

sub = effects[
    (effects.scope == "pooled")
    & (effects.metric == "faulty_pct")
    & (effects.method_a == "optimized")
].reset_index(drop=True)

for i, row in sub.iterrows():
    color = "#2563eb" if row.primary else "#64748b"

    ax.errorbar(
        row.mean_difference,
        i,
        xerr=[[
            row.mean_difference - row.ci_low
        ], [
            row.ci_high - row.mean_difference
        ]],
        fmt="o",
        color=color,
        capsize=4,
        markersize=7,
    )

ax.axvline(0, color="black", linestyle="--", alpha=0.6)

ax.set_yticks(
    range(len(sub)),
    [
        f"{r.split.title()}: Optimized - {LABELS[r.method_b]}"
        for _, r in sub.iterrows()
    ],
)

ax.invert_yaxis()
ax.set_xlabel("Faulty success difference (percentage points)")
ax.set_title("Optimized curriculum: paired effects and 95% CIs")
ax.grid(axis="x", alpha=0.2)
save(fig, "07_curriculum_effects")


# 8. Team-size effects, separated by measurement units.
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

metrics = [
    ("faulty_pct", "Faulty success", "Percentage points"),
    ("faulty_capped_steps", "Capped delivery time", "Steps"),
    ("fault_cost_pp", "Fault penalty", "Percentage points"),
]

for ax, (metric, title, xlabel) in zip(axes, metrics):
    sub = effects[
        (effects.scope == "team_size")
        & (effects.metric == metric)
    ].reset_index(drop=True)

    labels = []

    for i, row in sub.iterrows():
        significant = row.significant_holm
        color = "#16a34a" if significant else "#64748b"

        ax.errorbar(
            row.mean_difference,
            i,
            xerr=[[
                row.mean_difference - row.ci_low
            ], [
                row.ci_high - row.mean_difference
            ]],
            fmt="o",
            color=color,
            capsize=5,
            markersize=8,
        )

        labels.append(
            row.split.title()
            + (" *" if significant else "")
        )

    ax.axvline(0, color="black", linestyle="--", alpha=0.6)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(-0.5, 1.5)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.2)

fig.suptitle(
    "Team-size effects: 8 robots minus 4 robots\n"
    "95% CIs; * significant after Holm correction",
    fontweight="bold",
)

save(fig, "08_team_size_effects")


# 9. Training curves.
logs = []

for seed in range(201, 208):
    for robots in (4, 8):
        for arm in ARMS:
            name = f"dcv3_doorway_r{robots}_{arm}_s{seed}"
            log = pd.read_csv(Path("runs") / name / "log.csv")
            log["arm"] = arm
            log["seed"] = seed
            log["robots"] = robots
            logs.append(log)

logs = pd.concat(logs, ignore_index=True)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

metrics = [
    ("success_rate", "Training success rate"),
    ("mean_episode_reward", "Mean episode reward"),
    ("loss_actor", "Actor loss"),
    ("loss_critic", "Critic loss"),
]

for ax, (metric, title) in zip(axes.flat, metrics):
    for arm in ARMS:
        curve = (
            logs[logs.arm == arm]
            .groupby("iter")[metric]
            .mean()
            .rolling(10, min_periods=1)
            .mean()
        )

        ax.plot(
            curve.index + 1,
            curve,
            label=LABELS[arm],
            color=COLORS[arm],
            linewidth=1.8,
        )

    for boundary in (200, 400, 600):
        ax.axvline(
            boundary,
            color="gray",
            linestyle=":",
            alpha=0.5,
        )

    ax.set_title(title)
    ax.set_xlabel("Training iteration")
    ax.grid(alpha=0.15)

axes[0, 0].legend(fontsize=9, ncol=2)

fig.suptitle(
    "MAPPO training dynamics (10-round moving averages)",
    fontweight="bold",
)

save(fig, "09_training_dynamics")

print("\nALL FIGURES GENERATED")
