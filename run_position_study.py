"""Run the fixed-budget teacher comparison described in POSITION_TEACHER.md."""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "position_study"
SEEDS = (201, 202, 203, 204, 205)
ARMS = ("type", "type_side")
EVAL_SEEDS = (92061, 92071)
EPISODES = 200
ITERATIONS = 150
FRAMES_PER_BATCH = 10_000


def train(arm, seed, *, output=OUTPUT, iterations=ITERATIONS, save_at_iter=None):
    destination = output / f"{arm}_s{seed}"
    if destination.exists():
        with (destination / "log.csv").open() as f:
            rows = list(csv.DictReader(f))
        config = json.loads((destination / "config.json").read_text())
        matches = (config["seed"], config["fault_hint"], config["lr"], config["num_epochs"]) == (seed, arm, 0.0001, 8)
        midpoint_ok = (save_at_iter is None or
                       (config.get("save_at_iter") == save_at_iter and
                        (destination / f"policy_{save_at_iter * FRAMES_PER_BATCH}.pt").is_file()))
        if (matches and midpoint_ok and config["n_iters"] == iterations and len(rows) == iterations
                and int(rows[-1]["frames"]) == iterations * FRAMES_PER_BATCH
                and (destination / "policy.pt").is_file()):
            return
        raise RuntimeError(f"Incomplete run at {destination}")
    # Publish only a successfully completed run. A failed/interrupted process cannot
    # leave a partial checkpoint looking like the final result.
    with tempfile.TemporaryDirectory(dir=output, prefix=f".{destination.name}-") as temporary:
        run = Path(temporary) / "run"
        with (Path(temporary) / "training.txt").open("w") as log:
            cmd = [sys.executable, "-u", "train.py", "--run_name", str(run),
                   "--device", "cpu", "--seed", str(seed), "--fault_hint", arm,
                   "--fault_mode", "balanced", "--critic_focal", "--critic_faults",
                   "--init_nominal", "runs/baseline/policy.pt", "--n_iters", str(iterations),
                   "--frames_per_batch", str(FRAMES_PER_BATCH), "--num_epochs", "8",
                   "--lr", "0.0001"]
            if save_at_iter is not None:
                cmd.extend(["--save_at_iter", str(save_at_iter)])
            settings = {**os.environ, "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": str(seed)}
            result = subprocess.run(cmd, cwd=ROOT, env=settings, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError((Path(temporary) / "training.txt").read_text()[-4000:])
        (Path(temporary) / "training.txt").rename(run / "training.txt")
        run.rename(destination)
    print(f"Completed {destination.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ARMS, "type_side_contact"))
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    for training_seed in SEEDS:
        train(args.arm, training_seed)
