"""Common save formats and budgets for the matched learning curves."""

import os
import random
from pathlib import Path

import torch

ROOT = Path("results/longrun")
K = {"doorway": 8, "corner": 4}
H = {"doorway": 300, "corner": 500}
N = {"doorway": 132, "corner": 80}
B = {name: N[name] * H[name] for name in K}
LEARNED = ("mapush", "residual", "dagger", "ours", "adaptive", "clone", "bc")
EXTRA = ("distill", "contact", "gru", "memoryless")
MARKS = [round(j * 200 / 32) for j in range(1, 33)]


def folder(name, arm, seed):
    return ROOT / "train" / name / arm / f"s{seed}"


def atomic(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def snap(name, arm, seed, j, weights):
    atomic(
        {
            "env": name,
            "arm": arm,
            "seed": seed,
            "index": j,
            "weights": weights,
            "steps": (25 * j * B[name] // 4 if arm.startswith("plain") else MARKS[j - 1] * B[name]),
        },
        folder(name, arm, seed) / f"c{j:02d}.pt",
    )


def state(directory, i, model, opts, **more):
    atomic(
        dict(
            i=i,
            weights=model.state_dict(),
            opts=[o.state_dict() for o in opts],
            rng=torch.get_rng_state(),
            py=random.getstate(),
            **more,
        ),
        directory / "resume.pt",
    )


def resume(directory, model, opts):
    path = directory / "resume.pt"
    if not path.exists():
        return {"i": 0}
    o = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(o["weights"])
    for opt, d in zip(opts, o["opts"], strict=True):
        opt.load_state_dict(d)
    torch.set_rng_state(o["rng"])
    random.setstate(o["py"])
    return o


def finish(root, rounds):
    if rounds == 200:
        assert all((root / f"c{j:02d}.pt").is_file() for j in range(1, 33))
        (root / "DONE").write_text("200\n")
