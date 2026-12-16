"""Launch independent CPU workers and persist the stdout of each training run."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

root = Path("results/handoff")


def launch(args):
    name, arm, seed = args
    path = root / "models" / name / arm / f"s{seed}.pt"
    if path.exists():
        return
    module = "demos" if arm in ("bc", "dagger", "distill") else "learn"
    with open(root / "logs" / f"{name}_{arm}_s{seed}.log", "w") as log:
        print("start", *args, flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", f"experiments.handoff.{module}", name, arm, str(seed)],
            stderr=subprocess.STDOUT,
            stdout=log,
            check=True,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        )
    print("done", *args, flush=True)
    assert path.exists()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--env", nargs="+", default=["doorway", "corner"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    (root / "logs").mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(a.workers) as pool:
        jobs = [
            pool.submit(launch, (name, arm, seed))
            for arm in a.arms
            for seed in a.seeds
            for name in a.env
        ]
        for future in as_completed(jobs):
            future.result()
    print("COMPLETE")
