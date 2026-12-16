"""Independent scratch-pretrained pushers, paired spatial controls and actor fingerprints."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.after_fault.forks import CHECK, N
from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.common import weights
from experiments.longrun.report import digest
from experiments.matched.train import write
from experiments.passage.effort import effort
from experiments.passage.measure import MeasuredBatch, wall_gap
from transport.database import make_row, parse_faults

SEEDS = range(7101, 7106)


def name(seed, smoke):
    return f"extension_{'smoke' if smoke else 'open'}_{seed}"


def command(seed, smoke):
    original = json.loads(Path("runs/baseline/config.json").read_text())
    assert original["p_fault"] == 0 and original["n_agents"] == 4
    assert not original["obs_faults"] and not original["no_mask"]
    cfg = {
        k: v for k, v in original.items() if k not in ("no_mask", "obs_faults", "run_name", "seed")
    }
    assert cfg["frames_per_batch"] * cfg["n_iters"] == 20000000
    if smoke:
        cfg.update(num_envs=10, frames_per_batch=3000, n_iters=1, num_epochs=1)
    cmd = [
        sys.executable,
        "-m",
        "transport.train",
        "--scenario",
        "open",
        "--deterministic",
        "--run_name",
        name(seed, smoke),
        "--seed",
        str(seed),
    ]
    for k, v in cfg.items():
        cmd += ["--" + k, str(v)]
    return cmd


def pretrain(seed, smoke):
    actor = name(seed, smoke)
    path = Path("runs") / actor
    if not (path / "verified.json").exists():
        if path.exists():
            raise RuntimeError(f"Existing incomplete training directory {path}")
        subprocess.run(command(seed, smoke), check=True)
        cfg = json.loads((path / "config.json").read_text())
        assert cfg["seed"] == seed and cfg["scenario"] == "open" and not cfg["init_actor"]
        with (path / "log.csv").open() as f:
            log = list(csv.DictReader(f))
        frames = int(log[-1]["frames"])
        assert frames == (3000 if smoke else 20000000)
        assert all(torch.isfinite(v).all() for layer in weights(actor) for v in layer)
        write(
            path / "verified.json",
            {"frames": frames, "seed": seed, "model": digest(path / "policy.pt")},
        )
    fingerprint = digest(path / "policy.pt")
    assert fingerprint == json.loads((path / "verified.json").read_text())["model"]
    assert fingerprint != digest(Path("runs/baseline/policy.pt"))
    return actor


@torch.no_grad()
def play(row, arm, actor, times):
    b = MeasuredBatch(row, N)
    rule = Tracker(weights(actor), THRESHOLD, contact=True)
    rule.reset(b)
    drive = torch.zeros(N)
    wall = torch.zeros(N, dtype=torch.int32)
    prefix = hashlib.sha256()
    fingerprints = {}
    for t in range(b.steps):
        if t <= times[1]:
            prefix.update(b.obs.numpy().tobytes())
            if t in (*times, CHECK):
                fingerprints[t] = prefix.hexdigest()
        u = rule.act(b)
        live = ~b.stopped
        if t >= CHECK:
            u, _ = effort(b.obs, rule.release > 0, u, arm)
        b.step(u)
        wall += live & (wall_gap(b) < 0)
        drive += live * b.drive
    victim = torch.full((N,), -1)
    if row["faults"] != "healthy":
        onset = int(row["faults"].split("step:")[1].split("|")[0])
        assert (b.scn.trigger_step[:, 0] == onset).all()
        victim = b.scn.fault_robot[:, 0].clone()
        victim[(b.finish > 0) & (b.finish <= onset)] = -1
    return {
        "finish": b.finish.numpy(),
        "victim": victim.numpy(),
        "drive": drive.numpy(),
        "wall": wall.numpy(),
        "initial": b.hash,
        "decision": fingerprints[CHECK],
        "early": fingerprints[times[0]],
        "late": fingerprints[times[1]],
    }


def paired(actor, i, smoke):
    # Same starts for all independently trained actors and matched effort controls.
    start = 135000 + i if not smoke else 136000 + i
    rng = np.random.default_rng(start)
    geom = {
        "door_width": (0.5, 0.7, 0.8)[i % 3],
        "door_y": (0.15, 0.45)[(i // 6) % 2],
        "mirror": int(rng.integers(4)),
    }
    times = (int(rng.integers(31, 100)), int(rng.integers(111, 120)))
    results = {}
    prefix = None
    for condition, f in (
        ("healthy", "healthy"),
        ("opposed", f"adversarial|closest|step:{times[0]}|perm"),
    ):
        row = make_row(
            "doorway",
            geom,
            8,
            parse_faults(f),
            0.1 * ((i // 3) % 2),
            0.02 * ((i // 3) % 2),
            start,
            "replicate",
        )
        decision = None
        for arm in ("rear", "rotate"):
            result = play(row, arm, actor, times)
            prefix = prefix or result["early"]
            decision = decision or result["decision"]
            assert prefix == result["early"] and decision == result["decision"]
            results.update({f"{condition}_{arm}_{k}": v for k, v in result.items()})
    dest = Path("results/pushers") / actor
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / f"s{i:03}.npz"
    with file.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(
            f, **results, times=times, model=digest(Path("runs") / actor / "policy.pt")
        )
    file.with_suffix(".tmp").replace(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--spatial", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    actor = pretrain(a.seed, a.smoke)
    print(actor, "verified", flush=True)
    if a.spatial:
        for i in range(1 if a.smoke else 60):
            if not (Path("results/pushers") / actor / f"s{i:03}.npz").exists():
                paired(actor, i, a.smoke)
