"""Fixed-distribution checkpoint evaluation and convergence diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/dataset_curriculum_v3")
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

ARMS = ["natural", "matched", "forward", "reverse", "optimized"]
SEEDS = range(201, 208)
ROUNDS = range(0, 801, 50)

METRICS = [
    "success_pct",
    "healthy_pct",
    "faulty_pct",
    "capped_steps",
    "faulty_capped_steps",
]

records = []
complete_rounds = []

panel = pd.read_csv(ROOT / "dev_panel.csv")

for r in ROUNDS:
    cohort = []

    for robots in (4, 8):
        expected_ids = set(
            panel.loc[panel.robots == robots, "id"]
        )

        for arm in ARMS:
            for seed in SEEDS:
                name = f"dcv3_doorway_r{robots}_{arm}_s{seed}"

                path = (
                    ROOT / "dev" / name
                    / f"round{r:04d}" / "episodes.csv"
                )

                if not path.exists():
                    continue

                try:
                    df = pd.read_csv(path)
                except (OSError, ValueError):
                    continue

                if (
                    len(df) != 240
                    or set(df.id) != expected_ids
                    or df.duplicated(["id", "episode"]).any()
                    or not df.groupby("id").size().eq(20).all()
                ):
                    continue

                df["capped_steps"] = (
                    df.steps_to_delivery.fillna(301)
                )

                healthy = df[df.faults == "healthy"]
                faulty = df[df.faults != "healthy"]

                assert len(healthy) == 80
                assert len(faulty) == 160

                cohort.append({
                    "round": r,
                    "frames": r * 9900,
                    "robots": robots,
                    "arm": arm,
                    "seed": seed,
                    "episodes": len(df),
                    "success_pct": 100 * df.delivered.mean(),
                    "healthy_pct": 100 * healthy.delivered.mean(),
                    "faulty_pct": 100 * faulty.delivered.mean(),
                    "capped_steps": df.capped_steps.mean(),
                    "faulty_capped_steps": faulty.capped_steps.mean(),
                })

    print(f"Round {r:04d}: {len(cohort)}/70 models")

    # Only complete cohorts enter the analysis.
    if len(cohort) == 70:
        records.extend(cohort)
        complete_rounds.append(r)

if not records:
    raise SystemExit("No complete checkpoint cohorts available")

df = pd.DataFrame(records)

df.to_csv(
    ROOT / "dev_per_seed_metrics.csv",
    index=False,
)

aggregate = (
    df.groupby(["round", "robots", "arm"])[METRICS]
    .mean()
    .reset_index()
)

aggregate.to_csv(
    ROOT / "dev_aggregate.csv",
    index=False,
)

# Equal weighting across team sizes within each seed.
pooled = (
    df.groupby(["round", "arm", "seed"])[METRICS]
    .mean()
    .reset_index()
)


def interval(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    sd = values.std(ddof=1)
    margin = (
        stats.t.ppf(0.975, len(values) - 1)
        * sd / np.sqrt(len(values))
    )
    return mean, mean - margin, mean + margin


# Fixed development learning curves.
for metric in METRICS:
    fig, ax = plt.subplots(figsize=(10, 5.5))

    for arm in ARMS:
        sub = pooled[pooled.arm == arm]

        points = [
            (r, *interval(g[metric]))
            for r, g in sub.groupby("round")
        ]

        points = np.asarray(points)

        ax.plot(
            points[:, 0],
            points[:, 1],
            marker="o",
            markersize=3,
            label=arm.title(),
        )

        ax.fill_between(
            points[:, 0],
            points[:, 2],
            points[:, 3],
            alpha=0.12,
        )

    for boundary in (200, 400, 600):
        ax.axvline(
            boundary,
            color="gray",
            linestyle=":",
            alpha=0.5,
        )

    ax.set_xlabel("Training round")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title("Fixed development panel: " + metric)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"dev_{metric}.{ext}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


# Paired performance changes between predetermined checkpoints.
WINDOWS = [
    (0, 200),
    (0, 800),
    (200, 400),
    (400, 600),
    (200, 800),
    (600, 800),
    (700, 800),
    (750, 800),
]

changes = []

for arm in ARMS:
    sub = pooled[pooled.arm == arm]

    for metric in METRICS:
        pivot = sub.pivot(
            index="seed",
            columns="round",
            values=metric,
        )

        for start, end in WINDOWS:
            if start not in pivot or end not in pivot:
                continue

            delta = (pivot[end] - pivot[start]).dropna()

            assert len(delta) == 7

            mean, low, high = interval(delta)
            sd = delta.std(ddof=1)

            p = (
                stats.ttest_1samp(delta, 0).pvalue
                if sd > 0
                else (1.0 if mean == 0 else np.nan)
            )

            changes.append({
                "arm": arm,
                "metric": metric,
                "start_round": start,
                "end_round": end,
                "n_seeds": len(delta),
                "mean_change": mean,
                "ci_low": low,
                "ci_high": high,
                "p_value": p,
                "cohens_dz": mean / sd if sd > 0 else np.nan,
            })

changes = pd.DataFrame(changes)

if not changes.empty:
    changes["p_holm"] = np.nan

    p = changes.p_value.dropna().sort_values()

    adjusted = np.minimum(
        1.0,
        np.maximum.accumulate(
            p.to_numpy() * np.arange(len(p), 0, -1)
        )
    )

    changes.loc[p.index, "p_holm"] = adjusted

changes.to_csv(
    ROOT / "dev_checkpoint_changes.csv",
    index=False,
)

# Descriptive late-training slopes.
slopes = []

for (arm, seed), group in pooled.groupby(["arm", "seed"]):
    late = group[group["round"] >= 600]

    if len(late) < 3 or late["round"].max() != 800:
        continue

    for metric in METRICS:
        fit = stats.linregress(
            late["round"],
            late[metric],
        )

        slopes.append({
            "arm": arm,
            "seed": seed,
            "metric": metric,
            "change_per_100_rounds": fit.slope * 100,
        })

pd.DataFrame(slopes).to_csv(
    ROOT / "dev_late_slopes.csv",
    index=False,
)

print("\nCOMPLETE CHECKPOINT COHORTS:", complete_rounds)
print("Development evaluations:", len(df))
print("Development episodes:", df.episodes.sum())

if not changes.empty:
    late = changes[
        (changes.metric == "faulty_pct")
        & (changes.end_round == 800)
        & (changes.start_round >= 600)
    ]

    print("\nLATE-TRAINING FAULTY SUCCESS CHANGES")
    print(late.round(4).to_string(index=False))

print("\nCONVERGENCE ANALYSIS COMPLETE")
