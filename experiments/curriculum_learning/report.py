"""Generate curriculum learning results, paired statistics and figures."""

from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/curriculum_learning"

ARMS = ["healthy", "matched", "standard", "curriculum"]
CONDITIONS = ["healthy", "single_75", "single_150", "double_75"]
SEEDS = [201, 202, 203, 204, 205]
LABELS = ["Healthy", "Matched", "Standard", "Curriculum"]
COLORS = ["#64748b", "#2563eb", "#ea580c", "#16a34a"]
METRICS = ["success_300", "success_900", "mean_capped_steps"]

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def interval(values):
    values = list(values)
    n = len(values)
    critical = {4: 3.182446, 5: 2.776445}[n]
    mean = statistics.mean(values)
    margin = critical * statistics.stdev(values) / np.sqrt(n)
    return mean, mean - margin, mean + margin


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


df = pd.read_csv(OUT / "full/summary.csv")

assert len(df) == 80
assert not df.duplicated(["arm", "seed", "condition"]).any()
assert set(df.arm) == set(ARMS)
assert set(df.seed) == set(SEEDS)
assert set(df.condition) == set(CONDITIONS)
assert df.episodes.eq(400).all()

ood = (
    df[df.condition.isin(["single_150", "double_75"])]
    .groupby(["arm", "seed"])[METRICS]
    .mean()
)

clean = (
    df[df.condition == "healthy"]
    .set_index(["arm", "seed"])
)

ood["fault_delay"] = (
    ood["mean_capped_steps"] - clean["mean_capped_steps"]
)

aggregate = (
    df.groupby(["arm", "condition"])[METRICS]
    .mean()
    .reset_index()
)

aggregate.to_csv(OUT / "aggregate.csv", index=False)

ood_summary = ood.groupby("arm").mean().reindex(ARMS)
ood_summary.to_csv(OUT / "ood_summary.csv")

# Positive effects always favor curriculum.
effects = []
sensitivity = []

for control in ["healthy", "matched", "standard"]:
    for metric in METRICS + ["fault_delay"]:
        a = ood.loc["curriculum", metric]
        b = ood.loc[control, metric]

        if metric.startswith("success"):
            delta = (a - b) * 100
            unit = "percentage_points"
        else:
            delta = b - a
            unit = "actions"

        for selected, target in [
            (SEEDS, effects),
            (SEEDS[1:], sensitivity),
        ]:
            mean, lo, hi = interval(delta.loc[selected])

            target.append({
                "comparison": f"curriculum_vs_{control}",
                "metric": metric,
                "unit": unit,
                "n_seeds": len(selected),
                "mean_effect": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "curriculum_wins": int(
                    (delta.loc[selected] > 0).sum()
                ),
            })

effects = pd.DataFrame(effects)
effects.to_csv(OUT / "paired_effects.csv", index=False)

pd.DataFrame(sensitivity).to_csv(
    OUT / "sensitivity.csv", index=False
)

# Training logs and actual faulty-agent exposure.
logs = []

for arm in ARMS:
    for seed in SEEDS:
        log = pd.read_csv(
            ROOT / "runs" / f"{arm}_full_s{seed}" / "log.csv"
        )

        assert len(log) == 300
        assert log.frames.iloc[-1] == 3000000

        log["arm"] = arm
        log["seed"] = seed
        logs.append(log)

logs = pd.concat(logs, ignore_index=True)

exposure = (
    logs.groupby(["arm", "seed"])["frac_faulty"]
    .mean()
    .reset_index()
)

exposure.to_csv(OUT / "fault_exposure.csv", index=False)

# Figure 1: success under each fault schedule.
fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(CONDITIONS))
width = 0.19

for i, arm in enumerate(ARMS):
    values = (
        aggregate[aggregate.arm == arm]
        .set_index("condition")
        .reindex(CONDITIONS)["success_300"]
        * 100
    )

    ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=LABELS[i],
        color=COLORS[i],
    )

ax.set_xticks(x)
ax.set_xticklabels([
    "Healthy", "Single 75", "Single 150", "Double 75"
])
ax.set_ylabel("Delivery success within 300 actions (%)")
ax.set_ylim(0, 100)
ax.set_title("Delivery performance across fault schedules")
ax.legend(ncol=4)
ax.grid(axis="y", alpha=0.2)
save(fig, "success_vs_faults.png")

# Figure 2: additional delivery time caused by faults.
fig, ax = plt.subplots(figsize=(8, 5))

means = []
errors = []

for arm in ARMS:
    mean, lo, hi = interval(ood.loc[arm, "fault_delay"])
    means.append(mean)
    errors.append(hi - mean)

ax.bar(
    LABELS,
    means,
    yerr=errors,
    color=COLORS,
    capsize=5,
)

ax.set_ylabel("Additional capped delivery actions")
ax.set_title("Fault-induced delivery delay")
ax.grid(axis="y", alpha=0.2)
save(fig, "fault_induced_delay.png")

# Figure 3: paired curriculum effects by seed.
delta = (
    ood.loc["matched", "mean_capped_steps"]
    - ood.loc["curriculum", "mean_capped_steps"]
)

mean, lo, hi = interval(delta)

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    [str(s) for s in SEEDS],
    delta.reindex(SEEDS),
    color=[
        "#16a34a" if v > 0 else "#dc2626"
        for v in delta.reindex(SEEDS)
    ],
)

ax.axhline(0, color="black", linewidth=1)
ax.axhline(
    mean,
    color="#2563eb",
    linestyle="--",
    label=f"Mean: {mean:.2f} actions",
)

ax.set_xlabel("Training seed")
ax.set_ylabel("Actions saved by curriculum")
ax.set_title("Curriculum versus matched constant exposure")
ax.legend()
save(fig, "paired_seed_effects.png")

# Figure 4: development experiments.
phases = ["pilot", "pilot6m", "pretrained"]
phase_labels = [
    "1.2M scratch", "6M scratch", "Pretrained + 3M"
]

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(phases))

for i, arm in enumerate(ARMS):
    values = []

    for phase in phases:
        pilot = pd.read_csv(OUT / phase / "summary.csv")
        values.append(
            pilot[pilot.arm == arm].success_900.mean() * 100
        )

    ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=LABELS[i],
        color=COLORS[i],
    )

ax.set_xticks(x)
ax.set_xticklabels(phase_labels)
ax.set_ylim(0, 100)
ax.set_ylabel("Average success within 900 actions (%)")
ax.set_title("Development experiments")
ax.legend(ncol=4)
ax.grid(axis="y", alpha=0.2)
save(fig, "pilot_comparison.png")

# Figure 5: smoothed training-batch success.
fig, ax = plt.subplots(figsize=(10, 5))

for i, arm in enumerate(ARMS):
    curves = (
        logs[logs.arm == arm]
        .pivot(index="frames", columns="seed", values="success_rate")
        .rolling(20, min_periods=1)
        .mean()
    )

    average = curves.mean(axis=1) * 100

    ax.plot(
        average.index / 1e6,
        average,
        color=COLORS[i],
        label=LABELS[i],
    )

for boundary in [0.75, 1.5, 2.25]:
    ax.axvline(
        boundary,
        color="gray",
        linestyle=":",
        alpha=0.6,
    )

ax.set_xlabel("Fine-tuning frames (millions)")
ax.set_ylabel("Smoothed training-batch success (%)")
ax.set_ylim(0, 100)
ax.set_title("Training performance across five seeds")
ax.legend()
ax.grid(alpha=0.2)
save(fig, "learning_curves.png")

# Automatically generated research report.
primary = effects[
    (effects.comparison == "curriculum_vs_matched")
    & (effects.metric == "mean_capped_steps")
].iloc[0]

lines = [
    "# Curriculum Learning for Fault-Tolerant MAPPO",
    "",
    "## Research question",
    "",
    "Does progressively increasing fault probability improve",
    "cooperative transport compared with constant fault exposure?",
    "",
    "## Experimental protocol",
    "",
    "Four policies were fine-tuned from the same pretrained baseline",
    "actor using five paired training seeds and 3 million frames",
    "per policy. Critics and optimizers were initialized anew.",
    "",
    "| Arm | Episode fault probability |",
    "|---|---|",
    "| Healthy | 0% |",
    "| Matched | 37.5% |",
    "| Standard | 75% |",
    "| Curriculum | 0%, 25%, 50%, 75% |",
    "",
    "The curriculum used four equal 750,000-frame stages.",
    "Evaluation used 400 fresh layouts and four fault schedules,",
    "giving 32,000 final evaluation episodes.",
    "",
    "## Unseen fault schedules",
    "",
    "| Policy | Success@300 | Success@900 | Capped actions | Fault delay |",
    "|---|---:|---:|---:|---:|",
]

for arm in ARMS:
    r = ood_summary.loc[arm]

    lines.append(
        f"| {arm.title()} | "
        f"{r.success_300:.2%} | "
        f"{r.success_900:.2%} | "
        f"{r.mean_capped_steps:.2f} | "
        f"{r.fault_delay:.2f} |"
    )

lines.extend([
    "",
    "## Primary paired comparison",
    "",
    f"Curriculum saved an average of {primary.mean_effect:.2f} "
    "actions relative to matched constant exposure.",
    f"The paired 95% confidence interval was "
    f"[{primary.ci95_low:.2f}, {primary.ci95_high:.2f}] actions.",
    "",
    f"Curriculum performed better in "
    f"{primary.curriculum_wins} of five training seeds.",
    "",
    "The experiment did not establish a reliable advantage for",
    "progressive fault exposure over constant matched exposure.",
    "This does not demonstrate equivalence between the methods.",
    "",
    "## Development experiments",
    "",
    "Short from-scratch training produced weak transport policies.",
    "Increasing training to 6 million frames improved performance.",
    "The pretrained fine-tuning experiment achieved substantially",
    "higher absolute delivery success, motivating the final study.",
    "",
    "## Limitations",
    "",
    "- All final policies shared one pretrained actor checkpoint.",
    "- Seed 201 informed protocol selection; a sensitivity analysis",
    "  excludes that seed.",
    "- Fault probabilities were matched nominally, not by exact",
    "  realized faulty-agent exposure.",
    "- Evaluation focused on adversarial drive failures.",
    "- Confidence intervals reflect training-seed variation on",
    "  a fixed evaluation layout bank.",
    "- Development comparisons do not match total lifetime",
    "  training budgets.",
    "",
    "## Figures",
    "",
    "![Success by condition](success_vs_faults.png)",
    "",
    "![Fault-induced delay](fault_induced_delay.png)",
    "",
    "![Paired effects](paired_seed_effects.png)",
    "",
    "![Development experiments](pilot_comparison.png)",
    "",
    "![Learning curves](learning_curves.png)",
    "",
    "## Supporting data",
    "",
    "- `aggregate.csv`: condition-level averages.",
    "- `ood_summary.csv`: unseen-fault performance.",
    "- `paired_effects.csv`: paired 95% confidence intervals.",
    "- `sensitivity.csv`: results excluding seed 201.",
    "- `fault_exposure.csv`: realized faulty-agent exposure.",
    "- `full/`: individual evaluation episodes and summaries.",
])

(OUT / "RESULTS.md").write_text(
    "\n".join(lines) + "\n"
)

print("\nUNSEEN FAULT PERFORMANCE")
print(ood_summary.to_string())

print("\nPAIRED EFFECTS")
print(effects.to_string(index=False))

print("\nACTUAL FAULT EXPOSURE")
print(exposure.groupby("arm").frac_faulty.mean())

print(f"\nReport and figures saved to {OUT}")
