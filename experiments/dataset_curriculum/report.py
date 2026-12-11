"""Analyze dataset curriculum experiments with paired training seeds."""

import random
from pathlib import Path

import numpy as np
import pandas as pd

from transport.database import read_manifest

ROOT = Path("results/dataset_curriculum")
MANIFEST = "results/database/manifest.csv"

ARMS = ("forward", "reverse", "matched", "natural")
SEEDS = (201, 202, 203)
T_CRITICAL = 4.30265273  # 95% CI, df=2


def primary_ids(split, env, robots):
    rows = read_manifest(
        MANIFEST,
        split=split,
        env=env,
        robots=robots,
    )

    if split == "test":
        rows = random.Random(0).sample(
            rows, min(48, len(rows))
        )

    return {r["id"] for r in rows}


def interval(values):
    values = np.asarray(values, dtype=float)
    assert len(values) == 3

    mean = values.mean()
    margin = (
        T_CRITICAL
        * values.std(ddof=1)
        / np.sqrt(len(values))
    )

    return mean, mean - margin, mean + margin


def main():
    rows = []

    for split in ("test", "heldout"):
        envs = (
            ("open", "doorway")
            if split == "test"
            else ("doorway",)
        )

        for env in envs:
            for robots in (4, 8):
                ids = primary_ids(split, env, robots)
                assert len(ids) == 48

                for seed in SEEDS:
                    for arm in ARMS:
                        name = (
                            f"dc_{env}_r{robots}_{arm}_s{seed}"
                        )

                        p = ROOT / split / name

                        ep = pd.read_csv(p / "episodes.csv")
                        sm = pd.read_csv(p / "summary.csv")

                        df = ep[ep["id"].isin(ids)].copy()
                        summary = sm[sm["id"].isin(ids)].copy()

                        assert set(df["id"]) == ids
                        assert len(df) == 960
                        assert len(summary) == 48

                        df["capped_steps"] = (
                            df["steps_to_delivery"].fillna(301)
                        )

                        healthy = df[df["faults"] == "healthy"]
                        faulty = df[df["faults"] != "healthy"]

                        fault_summary = summary[
                            summary["faults"] != "healthy"
                        ]

                        assert fault_summary["fault_cost"].notna().all()

                        rows.append({
                            "split": split,
                            "env": env,
                            "robots": robots,
                            "arm": arm,
                            "seed": seed,
                            "missions": len(ids),
                            "episodes": len(df),
                            "success_pct":
                                100 * df["delivered"].mean(),
                            "healthy_pct":
                                100 * healthy["delivered"].mean(),
                            "faulty_pct":
                                100 * faulty["delivered"].mean(),
                            "capped_steps":
                                df["capped_steps"].mean(),
                            "faulty_capped_steps":
                                faulty["capped_steps"].mean(),
                            "matched_healthy_pct":
                                100 * fault_summary[
                                    "healthy_delivered"
                                ].mean(),
                            "fault_cost_pp":
                                100 * fault_summary[
                                    "fault_cost"
                                ].mean(),
                            "fault1_activation_pct":
                                100 * faulty[
                                    "fault1_started"
                                ].mean(),
                        })

    df = pd.DataFrame(rows)

    df.to_csv(ROOT / "final_metrics.csv", index=False)

    metrics = [
        "success_pct",
        "healthy_pct",
        "faulty_pct",
        "capped_steps",
        "faulty_capped_steps",
        "matched_healthy_pct",
        "fault_cost_pp",
        "fault1_activation_pct",
    ]

    aggregate = (
        df.groupby(["split", "env", "robots", "arm"])[metrics]
        .mean()
    )

    aggregate.to_csv(ROOT / "aggregate.csv")

    print("\n=== CORRECTED TEST RESULTS ===\n")
    print(aggregate.loc["test"].round(3).to_string())

    print("\n=== CORRECTED HELD-OUT RESULTS ===\n")
    print(aggregate.loc["heldout"].round(3).to_string())

    overall = (
        df.groupby(["split", "arm"])[metrics]
        .mean()
    )

    overall.to_csv(ROOT / "overall.csv")

    print("\n=== OVERALL RESULTS ===\n")
    print(overall.round(3).to_string())

    comparisons = [
        ("forward", "reverse"),
        ("forward", "matched"),
        ("reverse", "matched"),
        ("matched", "natural"),
        ("forward", "natural"),
        ("reverse", "natural"),
    ]

    effects = []

    for (split, env, robots), group in df.groupby(
        ["split", "env", "robots"]
    ):
        for metric in (
            "success_pct",
            "faulty_pct",
            "capped_steps",
            "fault_cost_pp",
        ):
            pivot = group.pivot(
                index="seed",
                columns="arm",
                values=metric,
            ).loc[list(SEEDS)]

            for a, b in comparisons:
                delta = pivot[a] - pivot[b]

                # Positive always favors strategy A.
                if metric in ("capped_steps", "fault_cost_pp"):
                    delta = -delta

                mean, low, high = interval(delta)

                effects.append({
                    "split": split,
                    "env": env,
                    "robots": robots,
                    "metric": metric,
                    "comparison": f"{a}_vs_{b}",
                    "mean_effect": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "seed201": delta.loc[201],
                    "seed202": delta.loc[202],
                    "seed203": delta.loc[203],
                    "positive_seeds": int((delta > 0).sum()),
                    "ci_excludes_zero": low > 0 or high < 0,
                })

    effects = pd.DataFrame(effects)
    effects.to_csv(ROOT / "paired_effects.csv", index=False)

    print("\n=== PAIRED SUCCESS EFFECTS ===\n")
    print(
        effects[effects["metric"] == "success_pct"][
            [
                "split",
                "env",
                "robots",
                "comparison",
                "mean_effect",
                "ci_low",
                "ci_high",
                "positive_seeds",
            ]
        ].round(3).to_string(index=False)
    )

    print("\n=== COMPARISONS WHOSE CI EXCLUDES ZERO ===\n")
    print(
        effects[effects["ci_excludes_zero"]]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== PRIMARY EVALUATION EPISODES ===")
    print(f"{df['episodes'].sum():,}")

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
