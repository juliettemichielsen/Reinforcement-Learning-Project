import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiments.dataset_curriculum_v3.evaluate_all import valid_eval

ROOT = Path("results/dataset_curriculum_v3")
OUT = ROOT / "selected"
LOGS = OUT / "evaluation_logs"

WORKERS = 24
EPISODES = 20

LOGS.mkdir(parents=True, exist_ok=True)

with (ROOT / "selected_checkpoints.csv").open() as f:
    MODELS = list(csv.DictReader(f))

assert len(MODELS) == 70
assert len({r["model"] for r in MODELS}) == 70


def evaluate(job):
    split, row = job

    name = row["model"]
    checkpoint = row["checkpoint"]
    robots = int(row["robots"])

    out = OUT / split / name
    expected_rows = 74 if split == "test" else 64

    if valid_eval(out, expected_rows):
        return split, name, "SKIPPED", 0

    assert (Path("runs") / name / checkpoint).is_file()

    env = os.environ.copy()

    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS"
    ):
        env[key] = "1"

    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-m",
        "experiments.dataset_curriculum_v3.evaluate",
        "--who", name,
        "--checkpoint", checkpoint,
        "--split", split,
        "--env", "doorway",
        "--robots", str(robots),
        "--episodes", str(EPISODES),
        "--device", "cpu",
        "--out", str(out)
    ]

    if split == "test":
        cmd += ["--sample", "48"]

    start = time.time()

    with (LOGS / f"{split}_{name}.log").open("w") as log:
        result = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env
        )

    elapsed = time.time() - start

    passed = (
        result.returncode == 0
        and valid_eval(out, expected_rows)
    )

    return split, name, "PASS" if passed else "FAILED", elapsed


def main():
    start = time.time()

    jobs = [
        (split, row)
        for split in ("test", "heldout")
        for row in MODELS
    ]

    print(f"Selected models: {len(MODELS)}", flush=True)
    print(f"Evaluation jobs: {len(jobs)}", flush=True)
    print(f"CPU workers: {WORKERS}", flush=True)

    failures = []

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(evaluate, job) for job in jobs]

        for i, future in enumerate(as_completed(futures), 1):
            split, name, status, elapsed = future.result()

            print(
                f"[{i}/{len(jobs)}] "
                f"{split} {name}: {status} "
                f"({elapsed:.1f}s)",
                flush=True
            )

            if status == "FAILED":
                failures.append((split, name))

    if failures:
        print("FAILED JOBS:", failures)
        raise SystemExit(1)

    total_episodes = 0

    for split, row in jobs:
        p = OUT / split / row["model"] / "episodes.csv"

        with p.open() as f:
            total_episodes += len(list(csv.DictReader(f)))

    assert total_episodes == 193200, total_episodes

    print(f"Total episodes: {total_episodes:,}")
    print(f"Wall time: {(time.time()-start)/60:.2f} minutes")
    print("ALL SELECTED CHECKPOINT EVALUATIONS COMPLETE")

    (OUT / "evaluation_complete.txt").write_text(
        time.ctime() + "\n"
    )


if __name__ == "__main__":
    main()
