"""Analyze learning dynamics across curriculum checkpoints."""

import random
from pathlib import Path

import pandas as pd
import numpy as np

from transport.database import read_manifest
from experiments.dataset_curriculum.report import interval

ROOT = Path("results/dataset_curriculum")
MANIFEST = "results/database/manifest.csv"

ARMS = ("forward", "reverse", "matched")
SEEDS = (201, 202, 203)


def main():
    rows = []
    total_episodes = 0
    verified = 0

    for env in ("open", "doorway"):
        for robots in (4, 8):
            missions = read_manifest(
                MANIFEST,
                split="dev",
                env=env,
                robots=robots,
            )

            primary = random.Random(0).sample(missions, 12)
            ids = {r["id"] for r in primary}
            reference = None

            for arm in ARMS:
                for seed in SEEDS:
                    name = f"dc_{env}_r{robots}_{arm}_s{seed}"

                    training = pd.read_csv(
                        Path("runs") / name / "missions.csv"
                    )

                    log = pd.read_csv(
                        Path("runs") / name / "log.csv"
                    )

                    for stage in (1, 2, 3, 4):
                        p = ROOT / "stages" / name / f"stage{stage}"

                        ep = pd.read_csv(p / "episodes.csv")
                        sm = pd.read_csv(p / "summary.csv")

                        assert ep.groupby("id").size().eq(20).all()
                        assert not ep.duplicated(["id", "episode"]).any()
                        assert ep["delivered"].isin([0, 1]).all()
                        assert ep["who"].eq(name).all()
                        assert set(ep["id"]) == set(sm["id"])
                        assert len(sm) == ep["id"].nunique()

                        signature = set(zip(ep["id"], ep["episode"]))

                        if reference is None:
                            reference = signature

                        assert signature == reference

                        df = ep[ep["id"].isin(ids)].copy()

                        assert len(df) == 240
                        assert set(df["id"]) == ids

                        df["capped_steps"] = (
                            df["steps_to_delivery"].fillna(301)
                        )

                        healthy = ep[ep["faults"] == "healthy"]
                        faulty = df[df["faults"] != "healthy"]

                        fault_summary = sm[
                            sm["id"].isin(ids)
                            & sm["faults"].ne("healthy")
                        ]

                        assert fault_summary["fault_cost"].notna().all()

                        start = (stage - 1) * 50
                        end = stage * 50

                        train_stage = training.iloc[start:end]
                        log_stage = log.iloc[start:end]

                        rows.append({
                            "env": env,
                            "robots": robots,
                            "arm": arm,
                            "seed": seed,
                            "stage": stage,
                            "frames": stage * 495000,
                            "success_pct":
                                100 * df["delivered"].mean(),
                            "healthy_pct":
                                100 * healthy["delivered"].mean(),
                            "faulty_pct":
                                100 * faulty["delivered"].mean(),
                            "matched_healthy_pct":
                                100 * fault_summary[
                                    "healthy_delivered"
                                ].mean(),
                            "fault_cost_pp":
                                100 * fault_summary[
                                    "fault_cost"
                                ].mean(),
                            "capped_steps":
                                df["capped_steps"].mean(),
                            "faulty_capped_steps":
                                faulty["capped_steps"].mean(),
                            "scheduled_fault_pct":
                                100 * train_stage[
                                    "faulty_mission"
                                ].mean(),
                            "actual_fault_pct":
                                100 * log_stage[
                                    "frac_faulty"
                                ].mean(),
                        })

                        verified += 1
                        total_episodes += len(ep)

    df = pd.DataFrame(rows)

    assert verified == 144

    df.to_csv(ROOT / "stage_metrics.csv", index=False)

    metrics = [
        "success_pct",
        "healthy_pct",
        "faulty_pct",
        "matched_healthy_pct",
        "fault_cost_pp",
        "capped_steps",
        "faulty_capped_steps",
        "scheduled_fault_pct",
        "actual_fault_pct",
    ]

    aggregate = (
        df.groupby(["env", "robots", "arm", "stage"])[metrics]
        .mean()
    )

    aggregate.to_csv(ROOT / "stage_aggregate.csv")

    print(f"\n{verified}/144 STAGE EVALUATIONS VERIFIED")
    print(f"Total stage episodes: {total_episodes:,}")

    print("\n=== OVERALL LEARNING DYNAMICS ===\n")

    overall = df.groupby(["arm", "stage"])[metrics].mean()
    print(overall.round(3).to_string())

    overall.to_csv(ROOT / "stage_overall.csv")

    print("\n=== FAULTY SUCCESS BY CONFIGURATION ===\n")

    print(
        df.groupby(
            ["env", "robots", "arm", "stage"]
        )["faulty_pct"]
        .mean()
        .unstack("stage")
        .round(3)
        .to_string()
    )

    changes = []

    for (env, robots, arm), group in df.groupby(
        ["env", "robots", "arm"]
    ):
        for metric in (
            "healthy_pct",
            "faulty_pct",
            "fault_cost_pp",
            "faulty_capped_steps",
        ):
            pivot = group.pivot(
                index="seed",
                columns="stage",
                values=metric,
            ).loc[list(SEEDS)]

            for start, end in ((1, 4), (3, 4)):
                delta = pivot[end] - pivot[start]

                mean, low, high = interval(delta)

                changes.append({
                    "env": env,
                    "robots": robots,
                    "arm": arm,
                    "metric": metric,
                    "comparison": f"stage{end}_minus_stage{start}",
                    "mean_change": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "seed201": delta.loc[201],
                    "seed202": delta.loc[202],
                    "seed203": delta.loc[203],
                    "positive_seeds": int((delta > 0).sum()),
                })

    changes = pd.DataFrame(changes)

    changes.to_csv(ROOT / "stage_changes.csv", index=False)

    print("\n=== REVERSE CURRICULUM: FINAL HEALTHY-ONLY STAGE ===\n")

    print(
        changes[
            changes["arm"].eq("reverse")
            & changes["comparison"].eq("stage4_minus_stage3")
        ].round(3).to_string(index=False)
    )

    print("\n=== FINAL-STAGE FAULTY SUCCESS CHANGE ===\n")

    print(
        changes[
            changes["metric"].eq("faulty_pct")
            & changes["comparison"].eq("stage4_minus_stage3")
        ].round(3).to_string(index=False)
    )

    print("\nStage analysis complete.")


if __name__ == "__main__":
    main()
