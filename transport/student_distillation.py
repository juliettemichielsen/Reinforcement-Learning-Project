"""Label student rollouts with a frozen teacher, outside the student actor."""

import json
from argparse import Namespace
from pathlib import Path

import torch

from transport.actor_memory import OBSERVATION_KEY
from transport.position_teacher import HINT_KEY
from transport.train import make_policy

TARGET = ("agents", "teacher_target")


def load_teacher(directory, env):
    run = Path(directory)
    cfg = Namespace(**json.loads((run / "config.json").read_text()))
    if cfg.fault_hint != "type_side" or not cfg.demonstrations:
        raise ValueError(f"Expected a demonstration-trained position teacher in {run}")
    actor = make_policy(env, cfg, "cpu")
    actor.load_state_dict(torch.load(run / "policy.pt", map_location="cpu", weights_only=True))
    return actor.eval().requires_grad_(False)


@torch.no_grad()
def label_rollout(teacher, rollout, *, mask_hint=False):
    inputs = rollout.select(OBSERVATION_KEY, HINT_KEY).reshape(-1)
    if mask_hint:
        # Replace the entry on a separate TensorDict. The PPO batch keeps its true labels.
        inputs = inputs.clone(recurse=False)
        inputs.set(HINT_KEY, torch.zeros_like(inputs[HINT_KEY]))
    actions = [teacher.get_dist(batch).deterministic_sample for batch in inputs.split(1000)]
    rollout.set(TARGET, torch.cat(actions).reshape_as(rollout["agents", "action"]))


def imitation_loss(student, batch):
    action = student.get_dist(batch.select(OBSERVATION_KEY)).deterministic_sample
    healthy = ~batch["agents", "info", "faulty"].squeeze(-1).bool()
    target = torch.where(healthy[..., None], batch[TARGET], action.detach())
    error = (action - target).square().mean(-1)
    opposing = batch[HINT_KEY][..., 2].bool()
    groups = [error[mask].mean() for mask in (healthy & opposing, healthy & ~opposing) if mask.any()]
    return torch.stack(groups).mean()
