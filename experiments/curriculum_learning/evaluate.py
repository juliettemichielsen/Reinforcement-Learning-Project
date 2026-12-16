"""Evaluate curriculum and constant-fault MAPPO policies."""

import argparse
import csv
import statistics
from pathlib import Path

import torch

from experiments.protocol import ROOT, EPISODES, write_csv
from experiments.teacher_exposure.evaluate import CASES, episodes
from experiments.training import sha
from transport.actor_memory import OBSERVATION_KEY
from transport.teacher_rollout import load_actor


ARMS = ("healthy", "matched", "standard", "curriculum")
SEEDS = (201, 202, 203, 204, 205)

DEV_LAYOUTS = (961103, 961121)
HOLDOUT_LAYOUTS = (971103, 971121)

HORIZON = 900
OUTPUT = ROOT / "results/curriculum_learning"


def evaluate_run(arm, seed, phase, layouts):
    run = ROOT / "runs" / f"{arm}_{phase}_s{seed}"
    checkpoint = run / "policy.pt"

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    digest = sha(checkpoint)

    actor, config = load_actor(run, "cpu")

    if list(actor.in_keys) != [OBSERVATION_KEY]:
        raise ValueError("Unexpected privileged actor inputs")

    if config.n_agents != 4:
        raise ValueError("Expected four robots")

    rows = []

    for layout in layouts:
        print(
            f"Evaluating {arm}, seed={seed}, layout={layout}",
            flush=True,
        )

        for row in episodes(
            actor, "student", layout, horizon=HORIZON
        ):
            rows.append(
                dict(
                    arm=arm,
                    seed=seed,
                    checkpoint_sha256=digest,
                    **row,
                )
            )

    expected = len(layouts) * EPISODES * len(CASES)

    if len(rows) != expected:
        raise ValueError(
            f"Expected {expected} episodes, got {len(rows)}"
        )

    dest = OUTPUT / phase / f"{arm}_s{seed}.csv"
    temp = dest.with_suffix(".tmp")
    write_csv(temp, rows)
    temp.replace(dest)

    return rows


def summarize(rows):
    summaries = []

    for arm in ARMS:
        seeds = sorted({
            int(r["seed"]) for r in rows if r["arm"] == arm
        })

        for seed in seeds:
            for condition, _, _ in CASES:
                times = [
                    int(r["delivery_step"])
                    for r in rows
                    if r["arm"] == arm
                    and int(r["seed"]) == seed
                    and r["condition"] == condition
                ]

                if not times:
                    continue

                summaries.append(dict(
                    arm=arm,
                    seed=seed,
                    condition=condition,
                    episodes=len(times),
                    success_300=sum(t <= 300 for t in times) / len(times),
                    success_900=sum(t <= 900 for t in times) / len(times),
                    mean_capped_steps=statistics.mean(
                        min(t, HORIZON) for t in times
                    ),
                ))

    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--phase",
        choices=("pilot", "pilot6m", "pretrained", "full"),
        default="pilot",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        choices=SEEDS,
        default=[201],
    )

    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    layouts = (
        DEV_LAYOUTS if args.phase in ("pilot", "pilot6m", "pretrained")
        else HOLDOUT_LAYOUTS
    )

    dest = OUTPUT / args.phase
    dest.mkdir(parents=True, exist_ok=True)

    rows = []

    for seed in args.seeds:
        for arm in ARMS:
            rows.extend(
                evaluate_run(arm, seed, args.phase, layouts)
            )

    # Verify identical starting states across all policies.
    fingerprints = {}

    for row in rows:
        key = int(row["layout"])

        if key in fingerprints:
            if fingerprints[key] != row["start_hash"]:
                raise ValueError("Starting layouts differ")
        else:
            fingerprints[key] = row["start_hash"]

    summaries = summarize(rows)
    write_csv(dest / "summary.csv", summaries)

    print()
    print("=" * 88)
    print(
        f"{'Policy':<12} {'Seed':<6} {'Condition':<15}"
        f"{'Success@300':>13} {'Success@900':>13}"
        f"{'Mean steps':>13}"
    )
    print("=" * 88)

    for row in summaries:
        print(
            f"{row['arm']:<12} "
            f"{row['seed']:<6} "
            f"{row['condition']:<15}"
            f"{row['success_300']:>12.1%} "
            f"{row['success_900']:>12.1%} "
            f"{row['mean_capped_steps']:>12.1f}"
        )

    print("=" * 88)
    print(f"Results saved to {dest}")


if __name__ == "__main__":
    main()
