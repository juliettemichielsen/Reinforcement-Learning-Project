"""Run matched continuations with one local decision after an unobserved event."""

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import numpy as np
import torch

from experiments.after_fault.benchmark import OUT
from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.common import weights
from experiments.handoff.policies import local
from experiments.passage.effort import effort
from experiments.passage.measure import MeasuredBatch, wall_gap
from transport.database import make_row, parse_faults

CHECK = 110
END = 170
N = 100
ARMS = ("near", "rear", "strong", "value", "snapshot", "diagnose")
CONDITIONS = ("healthy", "adversarial", "frozen")
SIZES = {"fit": 18, "eval": 24}


def mission(split, i, fault):
    # Every six rows cover two noise settings x three widths. Reverse timing across blocks.
    onset = (55, 85)[(i // 6 + i) % 2]
    noise = (i // 3) % 2
    geom = {"door_width": (0.45, 0.60, 0.90)[i % 3], "door_y": 0.30, "mirror": i % 4}
    seed = (94100 if split == "fit" else 95200) + i
    spec = "healthy" if fault == "healthy" else f"{fault}|closest|step:{onset}|perm"
    row = make_row("doorway", geom, 8, parse_faults(spec), 0.1 * noise, 0.02 * noise, seed, split)
    return row, onset


def history(obs, release):
    """Per-robot features from six observations over the preceding 50 steps."""
    frames = torch.stack(obs, 2)
    latest = frames[:, :, -1]
    features = local(latest, "doorway")[0]
    togoal = frames[..., 4:6].norm(dim=-1)
    todoor = (frames[..., 6:8] - frames[..., 11:13]).norm(dim=-1)
    speeds = frames[..., 8:10].norm(dim=-1)
    proximity = frames[..., 6:8].norm(dim=-1)
    # Current features come first, followed by five readings per historical quantity.
    now = torch.cat(
        [features, (release > 0).float()[..., None], togoal[..., -1:], todoor[..., -1:]], -1
    )
    past = torch.cat(
        [
            togoal[..., :-1] - togoal[..., -1:],
            todoor[..., :-1] - todoor[..., -1:],
            speeds[..., :-1],
            proximity[..., :-1],
        ],
        -1,
    )
    return torch.cat([now, past], -1)


@lru_cache(maxsize=1)
def models():
    from experiments.after_fault.learn import restore

    return restore()


@torch.no_grad()
def simulate(job):
    split, i, fault, arm = job
    torch.set_num_threads(1)
    row, onset = mission(split, i, fault)
    b = MeasuredBatch(row, N)
    rule = Tracker(weights("baseline"), THRESHOLD, contact=True)
    rule.reset(b)
    history_frames = []
    trajectory = []
    postwall = torch.zeros(N, dtype=torch.int32)
    postdrive = torch.zeros(N)
    selected = torch.zeros(N, 8, dtype=torch.bool)
    activation = torch.zeros_like(selected)
    prefix = hashlib.sha256()
    for t in range(b.steps):
        if t <= CHECK:
            prefix.update(b.obs.numpy().tobytes())
            if t == onset:
                pre = prefix.hexdigest()
            if t >= CHECK - 50 and t % 10 == 0:
                history_frames.append(b.obs)
        u = rule.act(b)
        if t == CHECK:
            x = history(history_frames, rule.release)
            if arm in ("strong", "rear"):
                selected.fill_(True)
            elif arm.startswith("sham_"):
                # Offline negative control. Reuse permission bits from the healthy
                # twin, but keep actual local geometry and all dynamics faulted.
                from experiments.after_fault.learn import read

                clean = torch.from_numpy(read(split, i, "healthy", "near")["x"])
                selected = models()[arm.removeprefix("sham_")](clean) > 0
            elif arm != "near":
                selected = models()[arm](x) > 0
            snapshot = prefix.hexdigest()
        if t >= CHECK and arm != "near":
            v, eligible = effort(
                b.obs, rule.release > 0, u, "strong" if arm == "strong" else "rear"
            )
            u = torch.where(selected[..., None], v, u)
        live = ~b.stopped
        b.step(u)
        if t >= CHECK:
            postwall += live & (wall_gap(b) < 0)
            postdrive += live * b.drive
            if arm != "near":
                activation |= selected & eligible & live[:, None] & ~b.unforced
        if CHECK <= b.t <= END:
            remaining = (b.pkg.state.pos - b.pkg.goal.state.pos).norm(dim=1)
            trajectory.append(torch.where(b.stopped, 0, remaining))
        if b.t >= END and b.stopped.all():
            break
    if fault == "healthy":
        victim = torch.full((N,), -1)
    else:
        assert (b.scn.trigger_step[:, 0] == onset).all()
        victim = b.scn.fault_robot[:, 0].clone()
        victim[(b.finish > 0) & (b.finish <= onset)] = -1
    path = OUT / split / f"{i:02}_{fault}_{arm}.npz"
    record = {
        "pre": pre,
        "snapshot": snapshot,
        "initial": b.hash,
        "onset": onset,
        "victim": victim.numpy(),
        "finish": b.finish.numpy(),
        "postwall": postwall.numpy(),
        "postdrive": postdrive.numpy(),
        "trajectory": torch.stack(trajectory, 1).numpy(),
        "selected": selected.numpy(),
        "activation": activation.numpy(),
    }
    if arm == "near":
        record["x"] = x.numpy()
    np.savez_compressed(path, **record)
    return path.name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=SIZES)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--learned", action="store_true")
    a = p.parse_args()
    arms = (
        ARMS[:2] if a.split == "fit" else (ARMS[:3] if a.fixed else ARMS[3:] if a.learned else ARMS)
    )
    faults = CONDITIONS[:2] if a.split == "fit" else CONDITIONS
    jobs = [(a.split, i, f, arm) for i in range(SIZES[a.split]) for f in faults for arm in arms]
    (OUT / a.split).mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as pool:
        for j, _ in enumerate(pool.map(simulate, jobs), 1):
            if j % 12 == 0:
                print(j, len(jobs), round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    main()
