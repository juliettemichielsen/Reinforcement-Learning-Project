"""Run equal-budget teachers and students with or without failures during teacher PPO."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile

from experiments.protocol import DEMO_FRAMES, PARENTS, ROOT, SEEDS
from experiments.students.train import NOMINAL
from experiments.training import relative, sha, train

OUTPUT = ROOT / "position_study/teacher_exposure"
ARMS = ("healthy", "exposed")


def bank(seed, *, output=OUTPUT, nominal=NOMINAL):
    import torch
    from transport.maneuver_demos import collect, load_demonstrations
    from transport.teacher_rollout import load_actor
    from transport.train import make_env

    dest = output / f"healthy_examples_s{seed}.pt"
    if not dest.exists():
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        actor, cfg = load_actor(ROOT / nominal.parent, "cpu")
        cfg.seed = 20000 + seed
        cfg.fault_mode = "balanced"
        cfg.fault_hint = "type_side"
        cfg.healthy_team = True
        env = make_env(cfg, cfg.num_envs, "cpu")
        try:
            data = collect(actor, env, DEMO_FRAMES, healthy_bank=True)
        finally:
            env.close()
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / dest.name
            torch.save(data, stage)
            try:
                os.link(stage, dest)
            except FileExistsError:
                pass  # A concurrent arm published its bank for this seed first.
    if not load_demonstrations(dest).get("healthy_bank"):
        raise ValueError(f"Expected a healthy demonstration bank at {dest}")
    return dest


def parent(seed, arm):
    base = dict(
        seed=seed,
        fault_hint="type_side",
        critic_faults=True,
        init_nominal=str(NOMINAL),
        n_iters=300,
        save_at_iter=150,
    )
    if arm == "healthy":
        dest = OUTPUT / f"healthy_parent_s{seed}"
        train(dest, dict(**base, healthy_team=True))
    else:
        dest = PARENTS / f"type_side_s{seed}"
        known = json.loads((ROOT / "results/demonstrations/parents.json").read_text())
        cfg = json.loads((dest / "config.json").read_text())
        if sha(dest / "policy.pt") != known[relative(dest / "policy.pt")] or any(
            cfg.get(k) != v for k, v in base.items()
        ):
            raise ValueError(f"Unexpected archived parent in {dest}")
    return dest


def run(seed, arm):
    source = parent(seed, arm)
    examples = bank(seed)
    teacher = OUTPUT / f"{arm}_teacher_s{seed}"
    settings = dict(
        seed=10000 + seed,
        fault_hint="type_side",
        critic_faults=True,
        n_iters=48,
        init_actor=relative(source / "policy.pt"),
        demonstrations=relative(examples),
    )
    if arm == "healthy":
        settings["healthy_team"] = True
    train(teacher, settings)
    train(
        OUTPUT / f"{arm}_student_s{seed}",
        dict(
            seed=40000 + seed,
            init_actor=str(NOMINAL),
            burst_faults=True,
            mask_teacher_hint=True,
            distill_teacher=relative(teacher),
            n_iters=60,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    for seed in args.seeds:
        # An invocation may resume while another worker is completing the same pair.
        with (OUTPUT / f".{args.arm}_s{seed}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(seed, args.arm)
