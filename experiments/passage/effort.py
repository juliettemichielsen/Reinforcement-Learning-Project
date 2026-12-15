"""Compare local effort rules on shared starts."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch

from experiments.handoff.approach import THRESHOLD, Tracker, direction
from experiments.handoff.batch import Batch
from experiments.handoff.common import weights
from experiments.longrun import score
from experiments.matched import run
from transport.database import make_row, parse_faults

OUT = Path("results/deadline")
GROUPS = {
    "healthy": "healthy",
    "immediate": "adversarial|closest|step:0|perm",
    "straddle": "adversarial|closest|door_straddle|perm",
    "double": "frozen|closest|door_near|perm;adversarial|closest|door_straddle|perm",
}


N = 80
ARMS = ("near", "strong", "rear", "rotate", "final", "front", "radial", "res_contact", "gru8")


def panel():
    for i in range(20):
        j = i % 10
        width = (0.45, 0.60, 0.90)[j % 3] if i < 10 else (0.50, 0.70, 0.80)[j % 3]
        offset = 0.30 if i < 10 else (0.15, 0.45)[j % 2]
        geom = {"door_width": width, "door_y": offset, "mirror": j % 4}
        noisy = (j // 2 + j) % 2 if j < 8 else j % 2
        for condition, faults in GROUPS.items():
            row = make_row(
                "doorway",
                geom,
                8,
                parse_faults(faults),
                0.1 * noisy,
                0.02 * noisy,
                89510 + i,
                split="pilot",
            )
            yield i, condition, row


def rotate(near, active):
    # Rotate boost assignments among nearby robots in index order.
    order = (~active).int().argsort(dim=1, stable=True)
    n = active.sum(1, keepdim=True).clamp_min(1)
    prev = (torch.arange(active.size(1)) - 1) % n
    source = order.gather(1, prev)
    rotated = torch.zeros_like(near).scatter_(1, order, near.gather(1, source)) & active
    assert torch.equal(rotated.sum(1), (near & active).sum(1))
    return rotated


def masks(x, released):
    """The actor needs only its own observation and previously latched release bit."""
    local_target = torch.where(released[..., None], -x[..., 4:6], direction(x, "track"))
    to_crate = x[..., 6:8]
    near = to_crate.norm(dim=-1) < 0.26
    behind = (local_target * to_crate).sum(-1) > 0
    return near, behind


def effort(x, released, u, mode):
    near, behind = masks(x, released)
    if mode == "near":
        use = torch.zeros_like(near)
    elif mode in ("strong", "radial"):
        use = near
    elif mode == "rear":
        use = near & behind
    elif mode == "rotate":
        # Offline control only. Preserve the count within each state's nearby set.
        use = rotate(behind, near)
    elif mode == "front":
        use = near & ~behind
    elif mode == "final":
        use = near & ((-x[..., 4:6] * x[..., 6:8]).sum(-1) > 0)
    else:
        raise ValueError(mode)
    v = 1.6 * u
    if mode == "radial":
        v = v / v.abs().amax(-1, keepdim=True).clamp_min(1.0)
    return torch.where(use[..., None], v.clamp(-1, 1), u), use


@torch.no_grad()
def play(job):
    i, condition, row, arm = job
    torch.set_num_threads(1)
    trained = arm in ("gru8", "res_contact")
    seed = i % 5 if trained else -1
    if arm == "gru8":
        model, sha = score.load("doorway", "gru", seed, 32)
    elif arm == "res_contact":
        model, sha = run.load("doorway", arm, seed, 64)
    else:
        model = Tracker(weights("baseline"), THRESHOLD, contact=True)
        sha = score.load("doorway", "strong", -1, 32)[1]
    b = Batch(row, N)
    model.reset(b)
    totals = torch.zeros(4, dtype=torch.long)
    for _ in range(b.steps):
        u = model.act(b)
        if not trained:
            action, use = effort(b.obs, model.release > 0, u, arm)
            near, behind = masks(b.obs, model.release > 0)
            live = ~b.stopped
        else:
            action = u
        b.step(action)
        if not trained:
            keep = live[:, None] & ~b.unforced & near
            totals += torch.stack(
                (
                    keep.sum(),
                    (use & keep).sum(),
                    (use & keep & behind).sum(),
                    (use & keep & ((action - u).abs().amax(-1) > 1e-6)).sum(),
                )
            )
        if b.stopped.all():
            break
    return {
        "root": i,
        "condition": condition,
        "mission": row["id"],
        "arm": arm,
        "seed": seed,
        "sha": sha,
        "initial": b.hash,
        "finish": b.finish.tolist(),
        "cross": b.cross.tolist(),
        "triggers": b.scn.trigger_step.tolist(),
        "victims": b.scn.fault_robot.tolist(),
        "counts": None if trained else totals.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = [(*r, a) for r in panel() for a in ARMS]
    t = time.monotonic()
    with (
        ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool,
        (OUT / "effort.tmp").open("w") as f,
    ):
        for n, d in enumerate(pool.map(play, jobs), 1):
            print(json.dumps(d, separators=(",", ":")), file=f, flush=True)
            if n % 36 == 0:
                print(n, len(jobs), round(time.monotonic() - t, 1), flush=True)
    (OUT / "effort.tmp").replace(OUT / "effort.jsonl")


if __name__ == "__main__":
    main()
