"""Run one matched arm of the local-observation experiment."""

import argparse
import csv
import json
from pathlib import Path

from experiments.protocol import FRAMES_PER_BATCH, ROOT, SEEDS, STUDY, TOTAL_FRAMES

from experiments.training import relative, train

OUTPUT = ROOT / "position_study/students"
FRESH = (811307, 811319)
ARMS = ("direct", "student")
NOMINAL = Path("runs/baseline/policy.pt")


def source_teacher(seed):
    return STUDY / f"demonstrated_s{seed}"


def verify(run, arm, seed):
    cfg = json.loads((run / "config.json").read_text())
    iterations = TOTAL_FRAMES // FRAMES_PER_BATCH
    teacher = str(source_teacher(seed).relative_to(ROOT)) if arm in ("student", "masked") else None
    required = dict(
        seed=40_000 + seed,
        fault_hint=None,
        obs_faults=False,
        burst_faults=True,
        distill_teacher=teacher,
        actor_memory="off",
        init_actor=str(NOMINAL),
        init_nominal=None,
        critic_focal=True,
        critic_faults=False,
        demonstrations=None,
        n_iters=iterations,
        lr=0.0001,
        num_epochs=8,
        frames_per_batch=FRAMES_PER_BATCH,
        fault_mode="balanced",
    )
    if bool(cfg.get("mask_teacher_hint", False)) != (arm == "masked"):
        raise ValueError(f"Unexpected teacher hint setting at {run}")
    if any(cfg.get(k) != v for k, v in required.items()) or not (run / "policy.pt").is_file():
        raise ValueError(f"Unexpected student configuration at {run}")
    with (run / "log.csv").open() as f:
        frames = [int(r["frames"]) for r in csv.DictReader(f)]
    if frames != list(range(FRAMES_PER_BATCH, TOTAL_FRAMES + 1, FRAMES_PER_BATCH)):
        raise ValueError(f"Wrong sample count at {run}")


def train_one(arm, seed):
    dest = OUTPUT / f"{arm}_s{seed}"
    options = dict(
        seed=40_000 + seed,
        init_actor=str(NOMINAL),
        burst_faults=True,
        n_iters=TOTAL_FRAMES // FRAMES_PER_BATCH,
    )
    if arm in ("student", "masked"):
        options["distill_teacher"] = relative(source_teacher(seed))
    if arm == "masked":
        options["mask_teacher_hint"] = True
    train(dest, options)
    verify(dest, arm, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ARMS, "masked"))
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    for seed in SEEDS:
        train_one(args.arm, seed)
