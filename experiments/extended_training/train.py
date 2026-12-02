"""Train paired teachers and students at the budgets in this study’s protocol."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile

from experiments.protocol import ROOT, SEEDS
from experiments.teacher_exposure.train import ARMS, bank
from experiments.training import relative, train, validate

OUTPUT = ROOT / "position_study/extended_training"
NOMINAL = OUTPUT / "nominal_20m_s0/policy.pt"


def short_teacher(teacher):
    """Expose the 480k imitation checkpoint to the existing student loader."""
    dest = teacher / "at_480k"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=teacher) as tmp:
            stage = Path(tmp) / "checkpoint"
            stage.mkdir()
            os.link(teacher / "policy_480000.pt", stage / "policy.pt")
            config = json.loads((teacher / "config.json").read_text())
            config.update(checkpoint_frames=480000, run_name=relative(dest))
            (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            stage.rename(dest)
    return dest


def run(seed, arm):
    parent = OUTPUT / f"{arm}_parent_s{seed}"
    teacher = OUTPUT / f"{arm}_teacher_s{seed}"
    settings = dict(fault_hint="type_side", critic_faults=True)
    if arm == "healthy":
        settings["healthy_team"] = True
    train(parent, dict(**settings, seed=seed, n_iters=300, init_nominal=relative(NOMINAL)))
    with (OUTPUT / f".bank_s{seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        examples = bank(seed, output=OUTPUT, nominal=NOMINAL)
    train(
        teacher,
        dict(
            **settings,
            seed=10000 + seed,
            n_iters=348,
            save_at_iter=48,
            demonstrations=relative(examples),
            init_actor=relative(parent / "policy.pt"),
        ),
    )
    student = dict(
        seed=40000 + seed, n_iters=120, save_at_iter=60, init_actor=relative(NOMINAL), burst_faults=True
    )
    for budget, source in (("3m6", short_teacher(teacher)), ("6m6", teacher)):
        train(
            OUTPUT / f"{arm}_student_{budget}_s{seed}",
            dict(**student, mask_teacher_hint=True, distill_teacher=relative(source)),
        )
    if arm == "healthy":
        train(OUTPUT / f"direct_student_s{seed}", student)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    validate(NOMINAL.parent, dict(n_iters=2000, seed=0, device="cpu", p_fault=0, deterministic=True), True)
    with (OUTPUT / f".{args.arm}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in SEEDS:
            run(seed, args.arm)
