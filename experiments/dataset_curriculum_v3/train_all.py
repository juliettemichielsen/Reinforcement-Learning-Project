"""Train all 70 V3 policies using a bounded CPU worker pool."""

import csv
import json
import os
import subprocess
import sys
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiments.dataset_curriculum_v3.schedule import ARMS

ROOT = Path("results/dataset_curriculum_v3")
LOGS = ROOT / "training_logs"

WORKERS = 24
ROUNDS = 800
FRAMES_PER_ROUND = 9900
SEEDS = range(201, 208)
ROBOTS = (4, 8)

LOGS.mkdir(parents=True, exist_ok=True)


def valid_run(name):
    run = Path("runs") / name

    try:
        cfg = json.loads((run / "config.json").read_text())

        with (run / "log.csv").open() as f:
            rows = list(csv.DictReader(f))

        with (run / "missions.csv").open() as f:
            missions = list(csv.DictReader(f))

        return (
            cfg["n_iters"] == ROUNDS
            and cfg["device"] == "cpu"
            and len(rows) == ROUNDS
            and len(missions) == ROUNDS
            and int(rows[-1]["frames"]) == ROUNDS * FRAMES_PER_ROUND
            and (run / "policy.pt").is_file()
            and all(
                (run / f"policy_round{r:04d}.pt").is_file()
                for r in range(0, ROUNDS + 1, 50)
            )
        )

    except (OSError, ValueError, KeyError, IndexError):
        return False


def train(job):
    robots, arm, seed = job
    name = f"dcv3_doorway_r{robots}_{arm}_s{seed}"

    if valid_run(name):
        return name, "SKIPPED", 0.0

    if (Path("runs") / name).exists():
        return name, "INCOMPLETE_EXISTING_RUN", 0.0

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
        "-m", "experiments.dataset_curriculum_v3.train",
        "--env", "doorway",
        "--robots", str(robots),
        "--arm", arm,
        "--run_name", name,
        "--device", "cpu",
        "--seed", str(seed),
        "--n_iters", str(ROUNDS),
        "--frames_per_round", "10000",
        "--num_epochs", "20",
        "--entropy_coef", "0.003",
        "--checkpoint_every", "50",
    ]

    start = time.monotonic()

    with (LOGS / f"{name}.log").open("w") as f:
        result = subprocess.run(
            cmd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    elapsed = time.monotonic() - start

    status = (
        "PASS"
        if result.returncode == 0 and valid_run(name)
        else "FAILED"
    )

    return name, status, elapsed


def main():
    jobs = [
        (robots, arm, seed)
        for seed in SEEDS
        for arm in ARMS
        for robots in (8, 4)
    ]

    assert len(jobs) == 70

    print(f"Starting {len(jobs)} jobs with {WORKERS} workers")
    print(f"Total target frames: {70 * ROUNDS * FRAMES_PER_ROUND:,}")

    start = time.monotonic()
    failures = []

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(train, job) for job in jobs]

        for i, future in enumerate(as_completed(futures), 1):
            name, status, elapsed = future.result()

            print(
                f"[{i:02d}/70] {name}: {status} "
                f"({elapsed / 60:.1f} min)",
                flush=True,
            )

            if status not in ("PASS", "SKIPPED"):
                failures.append(name)

    elapsed = time.monotonic() - start

    print(f"Total wall time: {elapsed / 3600:.2f} hours")
    print(f"Failures: {len(failures)}")

    if failures:
        print("\n".join(failures))
        raise SystemExit(1)

    print("ALL 70 TRAINING RUNS COMPLETE")


if __name__ == "__main__":
    main()
