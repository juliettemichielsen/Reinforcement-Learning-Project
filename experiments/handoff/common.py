"""Shared benchmark definitions, expert actions, and local features."""

from pathlib import Path

import torch
from torch.nn.functional import linear

from experiments.database.train import MANIFEST
from experiments.scenarios.corner_check import corner_aim
from experiments.scenarios.doorway_check import door_aim
from transport.database import read_manifest
from transport.goal_redirect import redirect

__all__ = [
    "ROOT",
    "SIZE",
    "STRIDE",
    "actor",
    "fixed",
    "missions",
    "routed",
    "script",
    "teacher",
    "weights",
]

ROOT = Path("results/handoff")
SIZE = {"doorway": 8, "corner": 4}
STRIDE = 10


def weights(name):
    saved = torch.load(Path("runs") / name / "policy.pt", weights_only=True, map_location="cpu")
    return [
        (saved[f"module.0.module.0.params.{i}.weight"], saved[f"module.0.module.0.params.{i}.bias"])
        for i in (0, 2, 4)
    ]


def actor(x, layers):
    """Deterministic path of the shared two-hidden-layer TanhNormal actor."""
    for w, b in layers[:-1]:
        x = torch.tanh(linear(x, w, b))
    return torch.tanh(linear(x, *layers[-1]).chunk(2, -1)[0])


def door_redirect(obs):
    """Line up, push through, then finish once the rear edge clears the wall."""
    door = obs[..., 11:13]
    rel = obs[..., 6:8] - door
    sx = (rel[..., :1] - obs[..., 4:5]).sign()
    along = rel[..., :1] * sx
    aligned = rel[..., 1:].abs() < 0.06
    target = torch.where(aligned | (along > -0.19), 0.45, -0.30)
    via = rel.clone()
    via[..., :1] -= sx * target
    x = obs[..., :11].clone()
    x[..., 4:6] = torch.where(along < 0.20, via, x[..., 4:6])
    return x


def missions(name, split):
    return read_manifest(MANIFEST, env=name, robots=SIZE[name], split=split)


def routed(x, name):
    return door_redirect(x) if name == "doorway" else redirect(x)


def script(b):
    """Vectorized version of the database scripted pusher, before faults."""
    aim = door_aim(b.scn) if b.name == "doorway" else corner_aim(b.scn)
    center = b.pkg.state.pos[:, None]
    d = aim[:, None] - center
    d = d / (d.norm(dim=-1, keepdim=True) + 1e-6)
    rel = b.pos - center
    behind = (rel * d).sum(-1, keepdim=True) < -0.12
    perp = torch.stack([-d[..., 1], d[..., 0]], -1)
    side = torch.sign((rel * perp).sum(-1, keepdim=True) + 1e-6)
    around = center + perp * side * 0.3 - d * 0.25
    push = center - d * 0.15
    v = torch.where(behind, push, around) - b.pos
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
    v = torch.where(behind, v + d * 0.7, v)
    return v / (v.norm(dim=-1, keepdim=True) + 1e-6)


def teacher(b, base):
    if b.name == "corner":
        return actor(redirect(b.obs), base)
    return torch.where((b.cross > 0)[:, None, None], actor(b.obs[..., :11], base), script(b))


def fixed(b, arm, base):
    if arm == "script":
        return script(b)
    if arm == "teacher":
        return teacher(b, base)
    if arm == "route":
        return actor(routed(b.obs, b.name), base)
    if arm == "plain":
        return actor(b.obs, base)
    raise ValueError(arm)
