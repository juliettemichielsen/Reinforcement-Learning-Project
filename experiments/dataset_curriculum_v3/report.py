"""Paired statistical analysis of curriculum V3."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/dataset_curriculum_v3")
ARMS = ["natural", "matched", "forward", "reverse", "optimized"]
SEEDS = range(201, 208)

records = []

for split in ("test", "heldout"):
    for seed in SEEDS:
        for robots in (4, 8):
            for arm in ARMS:
                name = f"dcv3_doorway_r{robots}_{arm}_s{seed}"
                path = ROOT / split / name / "episodes.csv"

                df = pd.read_csv(path)
                df = df[df["split"] == split].copy()

                df["capped_steps"] = (
                    df["steps_to_delivery"].fillna(301)
                )

                faulty = df[df.faults != "healthy"]
                healthy = df[df.faults == "healthy"]

                summary = pd.read_csv(path.parent / "summary.csv")
                summary = summary[summary["split"] == split]

                records.append({
                    "split": split,
                    "seed": seed,
                    "robots": robots,
                    "arm": arm,
                    "episodes": len(df),
                    "success_pct": 100 * df.delivered.mean(),
                    "faulty_pct": 100 * faulty.delivered.mean(),
                    "healthy_pct": 100 * healthy.delivered.mean(),
                    "capped_steps": df.capped_steps.mean(),
                    "faulty_capped_steps": faulty.capped_steps.mean(),
                    "fault_cost_pp": 100 * summary.fault_cost.mean(),
                    "activated_fault_cost_pp":
                        100 * summary.fault_cost_started.mean(),
                })

df = pd.DataFrame(records)
df.to_csv(ROOT / "per_seed_metrics.csv", index=False)

metrics = [
    "success_pct",
    "faulty_pct",
    "healthy_pct",
    "capped_steps",
    "faulty_capped_steps",
    "fault_cost_pp",
    "activated_fault_cost_pp",
]

aggregate = (
    df.groupby(["split", "robots", "arm"])[metrics]
    .mean().reset_index()
)

aggregate.to_csv(ROOT / "aggregate.csv", index=False)

overall = (
    df.groupby(["split", "arm"])[metrics]
    .mean().reset_index()
)

overall.to_csv(ROOT / "overall.csv", index=False)

effects = []

for split in ("test", "heldout"):
    for metric in metrics:
        sub = df[df.split == split]

        paired = sub.groupby(
            ["seed", "arm"]
        )[metric].mean().unstack()

        for baseline in ("natural", "matched", "forward", "reverse"):
            delta = (
                paired["optimized"] - paired[baseline]
            ).dropna()

            if len(delta) < 2:
                continue

            mean = delta.mean()
            sd = delta.std(ddof=1)
            se = sd / np.sqrt(len(delta))
            margin = stats.t.ppf(
                0.975, len(delta) - 1
            ) * se

            p = (
                stats.ttest_1samp(delta, 0).pvalue
                if sd > 0 else (1.0 if mean == 0 else 0.0)
            )

            effects.append({
                "split": split,
                "metric": metric,
                "comparison": f"optimized - {baseline}",
                "n_seeds": len(delta),
                "mean_difference": mean,
                "ci_low": mean - margin,
                "ci_high": mean + margin,
                "p_value": p,
                "cohens_dz": mean / sd if sd > 0 else np.nan,
                "primary": (
                    split == "test"
                    and metric == "faulty_pct"
                    and baseline == "matched"
                ),
            })

effects = pd.DataFrame(effects)
effects.to_csv(ROOT / "paired_effects.csv", index=False)

for split in ("test", "heldout"):
    fig, ax = plt.subplots(figsize=(10, 5))

    sub = df[df.split == split]
    means = sub.groupby(
        ["robots", "arm"]
    ).faulty_pct.mean().unstack().reindex(columns=ARMS)

    means.plot.bar(ax=ax)
    ax.set_ylabel("Faulty mission success (%)")
    ax.set_xlabel("Number of robots")
    ax.set_title(f"{split.title()} mission performance")
    ax.legend(title="Training method")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(ROOT / f"{split}_success.png", dpi=200)
    plt.close(fig)

# Training curves
curves = []

for seed in SEEDS:
    for robots in (4, 8):
        for arm in ARMS:
            name = f"dcv3_doorway_r{robots}_{arm}_s{seed}"
            log = pd.read_csv(Path("runs") / name / "log.csv")
            log["arm"] = arm
            log["robots"] = robots
            log["seed"] = seed
            curves.append(log)

curves = pd.concat(curves, ignore_index=True)

for metric in (
    "success_rate",
    "mean_episode_reward",
    "loss_actor",
    "loss_critic",
    "frac_faulty",
):
    fig, ax = plt.subplots(figsize=(10, 5))

    for arm in ARMS:
        curve = (
            curves[curves.arm == arm]
            .groupby("iter")[metric].mean()
            .rolling(10, min_periods=1).mean()
        )
        ax.plot(curve.index + 1, curve, label=arm)

    ax.set_xlabel("Training round")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / f"training_{metric}.png", dpi=200)
    plt.close(fig)

primary = effects[effects.primary]

report = [
    "# Dataset Curriculum Learning V3",
    "",
    "## Experimental design",
    "",
    "- Five training methods.",
    "- Doorway environments with four and eight robots.",
    "- Seven paired training seeds (201–207).",
    "- 70 independently trained policies.",
    "- 554.4 million training frames.",
    "- Entropy coefficient: 0.003.",
    "- Controlled arms share mission occurrences and environment seeds.",
    "",
    "## Overall results",
    "",
    "```",
    overall.round(3).to_string(index=False),
    "```",
    "",
    "## Primary hypothesis",
    "",
    "Optimized versus matched on faulty test missions.",
    "",
    "```",
    primary.round(4).to_string(index=False),
    "```",
    "",
    "## Secondary comparisons",
    "",
    "```",
    effects.round(4).to_string(index=False),
    "```",
    "",
    "Secondary p-values are exploratory and unadjusted.",
    "Positive success differences favor optimized.",
    "Negative delivery-time differences favor optimized.",
    "Fault activation can depend on policy performance.",
    "Training losses are not independent validation losses.",
]

(ROOT / "RESULTS.md").write_text("\n".join(report))

print(overall.round(3).to_string(index=False))
print("\nPRIMARY HYPOTHESIS")
print(primary.round(4).to_string(index=False))
print("\nReport saved:", ROOT / "RESULTS.md")
