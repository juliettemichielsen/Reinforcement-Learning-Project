"""Parallel final and checkpoint evaluation for V3."""

import csv
import os
import subprocess
import sys
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiments.dataset_curriculum_v3.schedule import ARMS
from experiments.dataset_curriculum_v3.train_all import valid_run

ROOT = Path("results/dataset_curriculum_v3")
LOGS = ROOT / "evaluation_logs"

WORKERS = 24
SEEDS = range(201, 208)
ROBOTS = (4, 8)
EPISODES = 20
ROUNDS = range(0, 801, 50)

LOGS.mkdir(parents=True, exist_ok=True)

MODELS = [
    (robots, arm, seed)
    for seed in SEEDS
    for arm in ARMS
    for robots in ROBOTS
]


def model_name(robots, arm, seed):
    return f"dcv3_doorway_r{robots}_{arm}_s{seed}"


def valid_eval(out, expected_rows):
    try:
        with (out / "episodes.csv").open() as f:
            episodes = list(csv.DictReader(f))

        with (out / "summary.csv").open() as f:
            summary = list(csv.DictReader(f))

        if len(summary) != expected_rows:
            return False

        if len(episodes) != expected_rows * EPISODES:
            return False

        keys = {
            (r["id"], r["episode"])
            for r in episodes
        }

        return len(keys) == len(episodes)

    except (OSError, ValueError, KeyError):
        return False


def evaluate(job):
    split, robots, arm, seed, checkpoint_round = job
    name = model_name(robots, arm, seed)

    if split == "dev":
        checkpoint = f"policy_round{checkpoint_round:04d}.pt"
        out = ROOT / "dev" / name / f"round{checkpoint_round:04d}"
        label = f"dev_{name}_r{checkpoint_round:04d}"
        expected_rows = 12

    else:
        checkpoint = "policy.pt"
        out = ROOT / split / name
        label = f"{split}_{name}"
        expected_rows = 74 if split == "test" else 64

    if valid_eval(out, expected_rows):
        return label, "SKIPPED", 0

    if not (Path("runs") / name / checkpoint).is_file():
        return label, "MISSING_CHECKPOINT", 0

    env = dict(os.environ)
    env.update({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    })

    cmd = [
        sys.executable,
        "-m", "experiments.dataset_curriculum_v3.evaluate",
        "--who", name,
        "--checkpoint", checkpoint,
        "--split", split,
        "--env", "doorway",
        "--robots", str(robots),
        "--episodes", str(EPISODES),
        "--device", "cpu",
        "--out", str(out),
    ]

    if split == "test":
        cmd += ["--sample", "48"]

    if split == "dev":
        cmd += [
            "--manifest", str(ROOT / "dev_panel.csv"),
            "--no_twins",
        ]

    start = time.monotonic()

    with (LOGS / f"{label}.log").open("w") as f:
        result = subprocess.run(
            cmd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    elapsed = time.monotonic() - start

    status = (
        "PASS"
        if result.returncode == 0
        and valid_eval(out, expected_rows)
        else "FAILED"
    )

    return label, status, elapsed


def run_phase(phase, jobs):
    print(
        f"\nSTARTING {phase}: {len(jobs)} jobs",
        flush=True,
    )

    failures = []
    start = time.monotonic()

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(evaluate, job) for job in jobs]

        for i, future in enumerate(as_completed(futures), 1):
            label, status, elapsed = future.result()

            print(
                f"[{phase} {i}/{len(jobs)}] "
                f"{label}: {status} ({elapsed:.1f}s)",
                flush=True,
            )

            if status not in ("PASS", "SKIPPED"):
                failures.append(label)

    elapsed = time.monotonic() - start

    print(
        f"{phase}: {elapsed / 60:.2f} min, "
        f"{len(failures)} failures",
        flush=True,
    )

    if failures:
        print("\n".join(failures))
        raise SystemExit(1)


def main():
    assert len(MODELS) == 70

    incomplete = [
        model_name(*model)
        for model in MODELS
        if not valid_run(model_name(*model))
    ]

    if incomplete:
        raise SystemExit(
            f"{len(incomplete)} incomplete training runs. "
            "Evaluation will not start."
        )

    start = time.monotonic()

    for split in ("test", "heldout"):
        jobs = [
            (split, robots, arm, seed, 800)
            for robots, arm, seed in MODELS
        ]

        run_phase(split, jobs)

    # Evaluate complete checkpoint cohorts in priority order.
    # Stage boundaries and the final training window come first.
    priority = [0, 200, 400, 600, 800, 700, 750]

    priority += [
        r for r in ROUNDS
        if r not in priority
    ]

    for r in priority:
        jobs = [
            ("dev", robots, arm, seed, r)
            for robots, arm, seed in MODELS
        ]

        run_phase(f"dev_round{r:04d}", jobs)

    elapsed = time.monotonic() - start

    print(f"\nTOTAL EVALUATION TIME: {elapsed / 3600:.2f} hours")
    print("ALL 1330 EVALUATION JOBS COMPLETE")


if __name__ == "__main__":
    main()
