"""Reproducible paired statistical analysis for curriculum V3."""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("results/dataset_curriculum_v3")

ARMS = [
    "natural",
    "matched",
    "forward",
    "reverse",
    "optimized",
]

METRICS = [
    "faulty_pct",
    "faulty_capped_steps",
    "fault_cost_pp",
]

df = pd.read_csv(ROOT / "per_seed_metrics.csv")

records = []
seed_records = []


def compare(split, scope, metric, a, b, delta):
    delta = delta.dropna().sort_index()

    n = len(delta)
    assert n == 7, (split, scope, metric, a, b, n)

    mean = float(delta.mean())
    sd = float(delta.std(ddof=1))
    se = sd / np.sqrt(n)
    margin = stats.t.ppf(0.975, n - 1) * se

    p = (
        float(stats.ttest_1samp(delta, 0).pvalue)
        if sd > 0
        else (1.0 if mean == 0 else np.nan)
    )

    primary = (
        split == "test"
        and scope == "pooled"
        and metric == "faulty_pct"
        and a == "optimized"
        and b == "matched"
    )

    records.append({
        "split": split,
        "scope": scope,
        "metric": metric,
        "method_a": a,
        "method_b": b,
        "n_seeds": n,
        "mean_difference": mean,
        "sd_difference": sd,
        "standard_error": se,
        "ci_low": mean - margin,
        "ci_high": mean + margin,
        "p_value": p,
        "cohens_dz": mean / sd if sd > 0 else np.nan,
        "primary": primary,
    })

    for seed, value in delta.items():
        seed_records.append({
            "split": split,
            "scope": scope,
            "metric": metric,
            "method_a": a,
            "method_b": b,
            "seed": seed,
            "difference": value,
        })


for split in ("test", "heldout"):
    sub = df[df.split == split]

    for metric in METRICS:

        # Curriculum comparisons, pooled across robot counts.
        pooled = (
            sub.groupby(["seed", "arm"])[metric]
            .mean().unstack()
        )

        for b, a in combinations(ARMS, 2):
            compare(
                split, "pooled", metric,
                a, b, pooled[a] - pooled[b]
            )

        # Curriculum comparisons within each team size.
        for robots in (4, 8):
            team = (
                sub[sub.robots == robots]
                .pivot(index="seed", columns="arm", values=metric)
            )

            for b, a in combinations(ARMS, 2):
                compare(
                    split, f"r{robots}", metric,
                    a, b, team[a] - team[b]
                )

        # Team-size comparisons pooled across training methods.
        teams = (
            sub.groupby(["seed", "robots"])[metric]
            .mean().unstack()
        )

        compare(
            split, "team_size", metric,
            "8 robots", "4 robots",
            teams[8] - teams[4]
        )

        # Team-size comparisons within each training method.
        for arm in ARMS:
            teams = (
                sub[sub.arm == arm]
                .pivot(index="seed", columns="robots", values=metric)
            )

            compare(
                split, f"team_size_{arm}", metric,
                "8 robots", "4 robots",
                teams[8] - teams[4]
            )


out = pd.DataFrame(records)

# Primary comparison is evaluated separately.
# All remaining comparisons form one conservative exploratory family.
out["p_holm"] = np.nan
out["p_bonferroni"] = np.nan

secondary = out.loc[
    ~out.primary & out.p_value.notna(), "p_value"
].sort_values()

m = len(secondary)

holm = np.minimum(
    1.0,
    np.maximum.accumulate(
        secondary.to_numpy() * np.arange(m, 0, -1)
    )
)

out.loc[secondary.index, "p_holm"] = holm

out.loc[secondary.index, "p_bonferroni"] = (
    secondary * m
).clip(upper=1.0)

out.loc[out.primary, "p_holm"] = (
    out.loc[out.primary, "p_value"]
)

out.loc[out.primary, "p_bonferroni"] = (
    out.loc[out.primary, "p_value"]
)

out["significant_raw"] = out.p_value < 0.05
out["significant_holm"] = out.p_holm < 0.05
out["significant_bonferroni"] = out.p_bonferroni < 0.05

out.to_csv(ROOT / "all_statistical_comparisons.csv", index=False)

pd.DataFrame(seed_records).to_csv(
    ROOT / "paired_seed_differences.csv", index=False
)

# Actual training mission exposure.
exposure = []

for seed in range(201, 208):
    for robots in (4, 8):
        for arm in ARMS:
            name = f"dcv3_doorway_r{robots}_{arm}_s{seed}"
            missions = pd.read_csv(
                Path("runs") / name / "missions.csv"
            )

            for stage, group in missions.groupby("stage"):
                exposure.append({
                    "seed": seed,
                    "robots": robots,
                    "arm": arm,
                    "stage": stage,
                    "rounds": len(group),
                    "faulty_rounds": group.faulty_mission.sum(),
                    "faulty_pct": 100 * group.faulty_mission.mean(),
                })

pd.DataFrame(exposure).to_csv(
    ROOT / "training_fault_exposure.csv", index=False
)

columns = [
    "split",
    "scope",
    "metric",
    "method_a",
    "method_b",
    "mean_difference",
    "ci_low",
    "ci_high",
    "p_value",
    "p_holm",
    "p_bonferroni",
    "cohens_dz",
]

print("========== PRIMARY HYPOTHESIS ==========")
print(out[out.primary][columns].round(6).to_string(index=False))

print("\n========== POOLED TEAM-SIZE EFFECTS ==========")
print(
    out[out.scope == "team_size"][columns]
    .round(6).to_string(index=False)
)

print("\n========== SIGNIFICANT AFTER HOLM CORRECTION ==========")
print(
    out[out.significant_holm][columns]
    .round(6).to_string(index=False)
)

print("\n========== ANALYSIS SUMMARY ==========")
print("Total comparisons:", len(out))
print("Primary comparisons:", out.primary.sum())
print("Exploratory correction family:", m)
print("Unadjusted significant:", out.significant_raw.sum())
print("Holm significant:", out.significant_holm.sum())
print("Bonferroni significant:", out.significant_bonferroni.sum())

print("\nSaved:")
print(ROOT / "all_statistical_comparisons.csv")
print(ROOT / "paired_seed_differences.csv")
print(ROOT / "training_fault_exposure.csv")
