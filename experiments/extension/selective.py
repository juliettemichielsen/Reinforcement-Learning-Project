"""Collect on-policy, calibrate locally, then compare full closed-loop policies."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from experiments.extension.forks import (
    CONDITIONS,
    PANELS,
    ROOT,
    TICKS,
    N,
    batches,
    collect,
    command,
    design,
    load,
)
from experiments.extension.recognition import ARMS, Policy, diagnostics, train
from experiments.extension.simulation import BASE, Simulation
from experiments.handoff.report import save
from experiments.longrun.base import atomic
from experiments.longrun.report import digest


def execute(workers, fn, jobs):
    torch.set_num_threads(1)
    start = time.monotonic()
    method = "fork" if sys.platform == "linux" else "spawn"
    with ProcessPoolExecutor(workers, mp_context=get_context(method)) as pool:
        for i, x in enumerate(pool.map(fn, jobs), 1):
            if i % 24 == 0 or i == len(jobs):
                print(i, len(jobs), round(time.monotonic() - start, 1), flush=True)
            yield x


def read_model(root, name="model"):
    state = torch.load(root / f"{name}.pt", map_location="cpu", weights_only=True)
    assert state["pusher"] == digest(Path("runs") / root.name / "policy.pt")
    return state


def snapshot(job):
    root, panel, i, c, smoke = job
    torch.set_num_threads(1)
    path = root / panel / f"{i:03}_{c}.npz"
    policy = Policy(read_model(root, "initial"), "history") if panel == "revisit" else None
    torch.manual_seed(456000 + i)
    collect(panel, i, c, root.name, path, policy, smoke)
    return int(load(path)["scheduled"])


def data(root, panel, workers, smoke):
    jobs = [
        (root, panel, i, c, smoke)
        for i in range(1 if smoke else PANELS[panel][1])
        for c in CONDITIONS
        if not (root / panel / f"{i:03}_{c}.npz").is_file()
    ]
    if jobs:
        print(panel, "new scheduled steps", sum(execute(workers, snapshot, jobs)), flush=True)
    return sum(int(d["scheduled"]) for d in batches(root, panel, smoke))


@torch.no_grad()
def run(row, actor, state, arm, gain=BASE):
    torch.manual_seed(81900 + int(row["seed"]))
    policy = Policy(state, arm)
    sim = Simulation(row, actor)
    choices = torch.zeros((N, 8), dtype=torch.long)
    b = sim.b
    effort = torch.zeros(2)
    proposals = torch.zeros(4, dtype=torch.long)
    for t in range(b.steps):
        u, ok = sim.observe()
        if t in TICKS:
            x = sim.features(u)
            if arm == "oracle":
                choices = policy(x, t, ok, active=(b.scn.trigger_step >= 0).any(1))
            else:
                choices = policy(x, t, ok)
            proposals += torch.bincount(choices[ok & ~b.stopped[:, None]], minlength=4)
        factor = gain if arm == "constant" and t >= TICKS[0] else BASE
        if t >= TICKS[0]:
            eligible = ok & ~b.stopped[:, None]
            effort[0] += eligible.sum()
            effort[1] += torch.tensor([factor, 1.0, 2.2, 1.0])[choices][eligible].sum()
        sim.step(command(sim, u, ok, choices, factor))
    trigger = b.scn.trigger_step.clone()
    trigger[(b.finish[:, None] > 0) & (trigger >= b.finish[:, None])] = -1
    return {
        "initial": b.hash,
        "out": sim.result(),
        "trigger": trigger[:, 0].numpy(),
        "triggers": trigger.T.numpy(),
        "victim": b.scn.fault_robot.T.numpy(),
        "cross": b.cross.numpy(),
        "actions": proposals.numpy(),
        "effort": effort.numpy(),
    }


def trial(job):
    root, panel, i, c, arm, gain, smoke = job
    torch.set_num_threads(1)
    row, _ = design(panel, i, c, smoke)
    result = run(row, root.name, read_model(root), arm, gain)
    path = root / "scores" / panel / f"{i:03}_{c}_{arm}.npz"
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **result)
    path.with_suffix(".tmp").replace(path)
    return 1


def rollout(root, panel, workers, smoke, arms, gain):
    dest = root / "scores" / panel
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [
        (root, panel, i, c, a, gain, smoke)
        for i in range(1 if smoke else PANELS[panel][1])
        for c in CONDITIONS
        for a in arms
        if not (dest / f"{i:03}_{c}_{a}.npz").exists()
    ]
    if jobs:
        print(panel, "scored batches", sum(execute(workers, trial, jobs)), flush=True)
    rows = []
    effort = np.zeros(2)
    for i in range(1 if smoke else PANELS[panel][1]):
        for c in CONDITIONS:
            scores = {a: load(dest / f"{i:03}_{c}_{a}.npz") for a in arms}
            if "history" in scores:
                effort += scores["history"]["effort"]
            if "rear" not in scores:
                continue
            ref = scores["rear"]
            check = load(root / panel / f"{i:03}_{c}.npz")
            assert np.array_equal(ref["out"][:, 0], check["finish"])
            for arm, result in scores.items():
                assert ref["initial"] == result["initial"] == check["initial"]
                t, w, d = result["out"].T
                hit = t > 0
                before = ref["out"][:, 0] > 0
                rows.append(
                    {
                        "index": i,
                        "condition": c,
                        "arm": arm,
                        "delivered": int(hit.sum()),
                        "n": N,
                        "triggered": int((result["trigger"] >= 0).sum()),
                        "rescues": int((hit & ~before).sum()),
                        "harms": int((~hit & before).sum()),
                        "wall": float(w.mean()),
                        "drive": float(d.mean()),
                        "steps": float(np.where(hit, t, 300).mean()),
                        "interventions": int(result["actions"][1:].sum()),
                    }
                )
    if rows:
        save(dest, "closed_loop.csv", rows)
    return float(effort[1] / max(1, effort[0]))


def study(root, workers, smoke, confirm=False):
    torch.set_num_threads(1)
    pusher = digest(Path("runs") / root.name / "policy.pt")
    if not confirm:
        root.mkdir(exist_ok=True, parents=True)
        stamp = root / "pusher.sha256"
        if stamp.exists():
            assert stamp.read_text() == pusher
        stamp.write_text(pusher)
        cost = {}
        for panel in ("fit", "calibrate", "revisit"):
            cost[panel] = data(root, panel, workers, smoke)
            if panel == "fit":
                continue
            dest = root / ("initial.pt" if panel == "calibrate" else "model.pt")
            if not dest.is_file():
                state = train(root, panel == "revisit", smoke)
                atomic({**state, "pusher": pusher, "scheduled": cost}, dest)
        measured = rollout(root, "calibrate", workers, smoke, ("history",), BASE)
        (root / "constant.txt").write_text(str(measured))
    panel = "confirm" if confirm else "pilot"
    state = read_model(root)
    gain = float((root / "constant.txt").read_text())
    data(root, panel, workers, smoke)
    torch.manual_seed(1919)
    save(root, panel + "_recognition.csv", list(diagnostics(state, root, panel, smoke)))
    print("Matched mean nominal gain", gain, "scheduled collection", state["scheduled"], flush=True)
    rollout(root, panel, workers, smoke, ARMS, gain)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--actor", default="baseline")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    if Path(a.actor).name != a.actor or a.actor in ("", ".", ".."):
        p.error("actor should be one run name")
    study(ROOT / ("smoke" if a.smoke else "full") / a.actor, a.workers, a.smoke, a.confirm)
