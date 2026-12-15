from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("results/dataset_curriculum_v3")
OUT = ROOT / "selected"

ARMS = ["natural", "matched", "forward", "reverse", "optimized"]

selection = pd.read_csv(ROOT / "selected_checkpoints.csv")

assert len(selection) == 70
assert selection["model"].nunique() == 70

records = []

for row in selection.itertuples():
    for split in ("test", "heldout"):
        final = pd.read_csv(
            ROOT / split / row.model / "episodes.csv"
        )

        selected = pd.read_csv(
            OUT / split / row.model / "episodes.csv"
        )

        expected = 1480 if split == "test" else 1280

        assert len(final) == len(selected) == expected

        keys = ["id", "episode"]

        assert not final.duplicated(keys).any()
        assert not selected.duplicated(keys).any()

        assert set(map(tuple, final[keys].values)) == set(
            map(tuple, selected[keys].values)
        )

        for checkpoint, df in [
            ("final", final),
            ("selected", selected)
        ]:
            df = df[df["split"] == split].copy()

            df["capped_steps"] = (
                df["steps_to_delivery"].fillna(301)
            )

            faulty = df[df["faults"] != "healthy"]
            healthy = df[df["faults"] == "healthy"]

            assert len(faulty) == (
                820 if split == "test" else 960
            )

            records.append({
                "split": split,
                "robots": row.robots,
                "arm": row.arm,
                "seed": row.seed,
                "checkpoint": checkpoint,
                "selected_round": row.round,
                "faulty_pct": 100 * faulty.delivered.mean(),
                "healthy_pct": 100 * healthy.delivered.mean(),
                "faulty_capped_steps": faulty.capped_steps.mean()
            })

df = pd.DataFrame(records)

assert len(df) == 280

df.to_csv(OUT / "per_seed_metrics.csv", index=False)

metrics = [
    "faulty_pct",
    "healthy_pct",
    "faulty_capped_steps"
]

aggregate = (
    df.groupby(["split", "robots", "arm", "checkpoint"])[metrics]
    .mean()
    .reset_index()
)

aggregate.to_csv(OUT / "aggregate.csv", index=False)

overall = (
    df.groupby(["split", "arm", "checkpoint"])[metrics]
    .mean()
    .reset_index()
)

overall.to_csv(OUT / "overall.csv", index=False)

effects = []

for split in ("test", "heldout"):
    for scope in ("pooled", "r4", "r8"):
        subset = df[df["split"] == split]

        if scope != "pooled":
            subset = subset[
                subset["robots"] == int(scope[1:])
            ]

        for arm in ARMS + ["all_methods"]:
            group = subset

            if arm != "all_methods":
                group = group[group["arm"] == arm]

            for metric in metrics:
                paired = (
                    group.groupby(["seed", "checkpoint"])[metric]
                    .mean()
                    .unstack()
                    .dropna()
                )

                if paired.empty:
                    continue

                delta = paired["selected"] - paired["final"]

                n = len(delta)
                assert n == 7

                mean = delta.mean()
                sd = delta.std(ddof=1)
                se = sd / np.sqrt(n)

                margin = stats.t.ppf(0.975, n-1) * se

                if sd == 0:
                    p = 1.0 if mean == 0 else 0.0
                    dz = np.nan
                else:
                    p = stats.ttest_1samp(delta, 0).pvalue
                    dz = mean / sd

                effects.append({
                    "split": split,
                    "scope": scope,
                    "arm": arm,
                    "metric": metric,
                    "n_seeds": n,
                    "final_mean": paired["final"].mean(),
                    "selected_mean": paired["selected"].mean(),
                    "mean_change": mean,
                    "ci_low": mean - margin,
                    "ci_high": mean + margin,
                    "p_value": p,
                    "cohens_dz": dz
                })

effects = pd.DataFrame(effects)

# Holm correction across exploratory comparisons.
p = effects["p_value"].to_numpy()
order = np.argsort(p)
m = len(p)

adjusted = np.maximum.accumulate(
    (m - np.arange(m)) * p[order]
)

holm = np.empty(m)
holm[order] = np.minimum(adjusted, 1)

effects["p_holm"] = holm
effects["significant_raw"] = effects.p_value < 0.05
effects["significant_holm"] = effects.p_holm < 0.05

effects.to_csv(OUT / "paired_effects.csv", index=False)

print("===== OVERALL SELECTED VS FINAL =====")
print(overall.round(3).to_string(index=False))

print("\n===== TEAM-SPECIFIC RESULTS =====")
print(aggregate.round(3).to_string(index=False))

print("\n===== POOLED FAULTY SUCCESS COMPARISONS =====")
print(
    effects[
        (effects.scope == "pooled")
        & (effects.metric == "faulty_pct")
    ].round(5).to_string(index=False)
)

print("\n===== ALL-METHOD CHECKPOINT EFFECT =====")
print(
    effects[
        (effects.scope == "pooled")
        & (effects.arm == "all_methods")
    ].round(5).to_string(index=False)
)

print("\n===== HOLM-SIGNIFICANT COMPARISONS =====")
print(
    effects[effects.significant_holm]
    .round(5).to_string(index=False)
)

print("\n===== STATISTICAL SUMMARY =====")
print("Total comparisons:", len(effects))
print("Raw significant:", effects.significant_raw.sum())
print("Holm significant:", effects.significant_holm.sum())

print("\nSELECTED CHECKPOINT COMPARISON COMPLETE")
