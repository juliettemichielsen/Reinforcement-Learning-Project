"""Train the paired demonstration study and publish complete runs atomically."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from experiments.protocol import (ARMS, DEMO_FRAMES, FRAMES_PER_BATCH, PARENTS, ROOT, SEEDS, STUDY,
                                 ppo_iterations, validated_run_config)
from transport.maneuver_demos import collect
from transport.teacher_rollout import load_actor
from transport.train import make_env


def make_bank(seed, parent):
    dest = STUDY / f"examples_s{seed}.pt"
    if dest.exists():
        return dest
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
    parent = PARENTS / f"type_side_s{seed}"
    dest = STUDY / f"{arm}_s{seed}"
    demo = arm == "demonstrated"
    iterations = ppo_iterations(arm)
    if dest.exists():
        validated_run_config(dest, seed, arm)
        return
    examples = make_bank(seed, parent) if demo else None
    with tempfile.TemporaryDirectory(dir=STUDY, prefix=f".{dest.name}-") as tmp:
        run = Path(tmp) / "run"
        cmd = [sys.executable, "-u", "-m", "transport.train", "--run_name", str(run), "--device", "cpu",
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
        config_path = run / "config.json"
        config = json.loads(config_path.read_text())
        config["run_name"] = str(dest.relative_to(ROOT))
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        validated_run_config(run, seed, arm)
        run.rename(dest)
    print(f"Completed {dest.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    STUDY.mkdir(exist_ok=True)
    for seed in SEEDS:
        train_one(seed, args.arm)
