"""Train the paired demonstration study and publish complete runs atomically."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from evaluate_critic_study import load_actor
from maneuver_demos import DEMO_FRAMES, collect
from run_budget_followup import EXTENDED
from run_position_study import FRAMES_PER_BATCH, OUTPUT, ROOT, SEEDS
from train import make_env

STUDY = OUTPUT / "demonstrations"
ARMS = ("ordinary", "demonstrated")
FRESH = (731407, 731417)
BUDGET = 600_000


def make_bank(seed, parent):
    dest = STUDY / f"examples_s{seed}.pt"
    if not dest.exists():
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        actor, cfg = load_actor(parent, "cpu")
        cfg.seed = 20_000 + seed
        env = make_env(cfg, cfg.num_envs, "cpu")
        try:
            data = collect(actor, env, DEMO_FRAMES)
        finally:
            env.close()
        with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
            stage = Path(tmp) / dest.name
            torch.save(data, stage)
            os.link(stage, dest)
        print(f"Seed {seed} collected {int(data['healthy'].sum())} healthy actions in {data['frames']} frames",
              flush=True)
    return dest


def train_one(seed, arm):
    parent = EXTENDED / f"type_side_s{seed}"
    dest = STUDY / f"{arm}_s{seed}"
    demo = arm == "demonstrated"
    iterations = (BUDGET - (DEMO_FRAMES if demo else 0)) // FRAMES_PER_BATCH
    if dest.exists():
        with (dest / "log.csv").open() as f:
            logs = list(csv.DictReader(f))
        cfg = json.loads((dest / "config.json").read_text())
        if (cfg["seed"] != seed + 10_000 or bool(cfg["demonstrations"]) != demo or
                len(logs) != iterations or int(logs[-1]["frames"]) != iterations * FRAMES_PER_BATCH or
                not (dest / "policy.pt").is_file()):
            raise ValueError(f"Incomplete or mismatched run {dest}")
        return
    examples = make_bank(seed, parent) if demo else None
    with tempfile.TemporaryDirectory(dir=STUDY, prefix=f".{dest.name}-") as tmp:
        run = Path(tmp) / "run"
        cmd = [sys.executable, "-u", "train.py", "--run_name", str(run), "--device", "cpu",
               "--seed", str(seed + 10_000), "--fault_hint", "type_side", "--fault_mode", "balanced",
               "--critic_focal", "--critic_faults", "--init_actor", str((parent / "policy.pt").relative_to(ROOT)),
               "--n_iters", str(iterations), "--frames_per_batch", str(FRAMES_PER_BATCH),
               "--num_epochs", "8", "--lr", "0.0001"]
        if examples:
            cmd.extend(["--demonstrations", str(examples.relative_to(ROOT))])
        log = Path(tmp) / "training.txt"
        settings = {**os.environ, "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": str(seed + 10_000)}
        with log.open("w") as stream:
            result = subprocess.run(cmd, cwd=ROOT, env=settings, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(log.read_text()[-5000:])
        log.rename(run / log.name)
        run.rename(dest)
    print(f"Completed {dest.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    STUDY.mkdir(exist_ok=True)
    for seed in SEEDS:
        train_one(seed, args.arm)
