"""Score the extended study's saved policies on the layout bank fixed before training."""

import argparse
import csv
from pathlib import Path
import tempfile

import torch

from experiments.protocol import SEEDS, write_csv
from experiments.teacher_exposure.evaluate import CASES, episodes
from experiments.extended_training.train import OUTPUT
from experiments.teacher_exposure.train import ARMS
from experiments.training import sha
from transport.teacher_rollout import load_actor

RESULTS = OUTPUT / "holdout_900"
LAYOUTS = (877103, 877121)


def checkpoints(arm):
    for role, budget, name in (
        ("student", "6m6", "policy.pt"),
        ("student", "3m6", "policy.pt"),
        ("student", "6m6", "policy_600000.pt"),
        ("student", "3m6", "policy_600000.pt"),
        ("teacher", "", "policy.pt"),
        ("teacher", "", "policy_480000.pt"),
    ):
        for seed in SEEDS:
            stem = f"{arm}_{role}_{budget}_s{seed}" if budget else f"{arm}_{role}_s{seed}"
            yield OUTPUT / stem, role, name
    if arm == "healthy":
        for seed in SEEDS:
            for name in ("policy.pt", "policy_600000.pt"):
                yield OUTPUT / f"direct_student_s{seed}", "student", name


def score(run, role, name, layouts):
    dest = RESULTS / f"{run.name}_{Path(name).stem}.csv"
    checkpoint = run / name
    digest = sha(checkpoint)
    if dest.exists():
        with dest.open() as f:
            prior = list(csv.DictReader(f))
        if len(prior) != len(layouts) * 200 * len(CASES) or any(
            r["checkpoint_sha256"] != digest for r in prior
        ):
            raise ValueError(f"Inconsistent evaluation at {dest}")
        return
    actor, _ = load_actor(run, "cpu")
    if name != "policy.pt":
        actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    rows = [
        dict(checkpoint_sha256=digest, **row)
        for layout in layouts
        for row in episodes(actor, role, layout, horizon=900)
    ]
    with tempfile.TemporaryDirectory(dir=RESULTS) as tmp:
        stage = Path(tmp) / dest.name
        write_csv(stage, rows)
        stage.rename(dest)
    print(dest.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    RESULTS.mkdir(exist_ok=True)
    for run, role, name in checkpoints(args.arm):
        score(run, role, name, LAYOUTS)
