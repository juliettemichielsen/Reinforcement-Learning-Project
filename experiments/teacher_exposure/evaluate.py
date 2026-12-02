"""Evaluate fixed checkpoints on paired familiar and unseen drive-failure schedules."""

import argparse
from pathlib import Path
import tempfile

import torch

from transport.actor_memory import OBSERVATION_KEY
from experiments.protocol import EPISODES, HORIZON, SEEDS, write_csv
from experiments.hint_ablation.evaluate import Branch, commands
from transport.position_teacher import HINT_KEY
from experiments.teacher_exposure.train import ARMS, OUTPUT
from experiments.training import sha
from transport.teacher_rollout import load_actor

LAYOUTS = (852407, 852419)
# condition, number of failed drives, duration in actions
CASES = (("healthy", 0, 0), ("single_75", 1, 75), ("single_150", 1, 150), ("double_75", 2, 75))
OOD = ("single_150", "double_75")


def affected_robots(layout):
    first = torch.randint(4, (EPISODES,), generator=torch.Generator().manual_seed(layout + 1))
    offset = torch.randint(1, 4, (EPISODES,), generator=torch.Generator().manual_seed(layout + 2))
    return torch.stack((first, (first + offset) % 4), dim=1)


@torch.no_grad()
def episodes(actor, role, layout, *, horizon=HORIZON):
    victims = affected_robots(layout)
    zeros = torch.zeros(EPISODES, 4, 4)
    rows = []
    first_state = first_action = None
    for name, count, duration in CASES:
        branch = Branch(layout, horizon)
        state = branch.fingerprint()
        if first_state is None:
            first_state = state
        if first_state != state:
            raise ValueError("Starting states differ between fault schedules")
        drive_mask = branch.env.scenario.faulty
        drive_mask.scatter_(1, victims[:, :count], True)
        if not drive_mask.sum(1).eq(count).all():
            raise ValueError("Incorrect number of affected robots")
        for step in range(horizon):
            if step == duration:
                drive_mask.zero_()
            if role == "teacher":
                branch.input.set(HINT_KEY, zeros)
            action = commands(actor, branch)
            if step == 0:
                if first_action is None:
                    first_action = action.clone()
                if not torch.equal(action, first_action):
                    raise ValueError("Policy received information about a fault before it acted")
            branch.step(action, step)
        rows.extend(
            dict(
                layout=layout,
                scene=i,
                start_hash=state,
                condition=name,
                affected_first=int(victims[i, 0]) if count else -1,
                affected_second=int(victims[i, 1]) if count == 2 else -1,
                delivery_step=int(t),
            )
            for i, t in enumerate(branch.time)
        )
    return rows


def evaluate(seed, arm, role):
    run = OUTPUT / f"{arm}_{role}_s{seed}"
    dest = run / "holdout.csv"
    if dest.exists():
        return
    actor, _ = load_actor(run, "cpu")
    keys = [OBSERVATION_KEY] + ([HINT_KEY] if role == "teacher" else [])
    if list(actor.in_keys) != keys:
        raise ValueError(f"Unexpected inputs for {role}")
    digest = sha(run / "policy.pt")
    rows = [
        dict(seed=seed, arm=arm, role=role, actor_hash=digest, **r)
        for layout in LAYOUTS
        for r in episodes(actor, role, layout)
    ]
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        stage = Path(tmp) / dest.name
        write_csv(stage, rows)
        stage.rename(dest)
    print(f"Evaluated {run.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in args.seeds:
        for arm in args.arms:
            for role in ("teacher", "student"):
                evaluate(seed, arm, role)
