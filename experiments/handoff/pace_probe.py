"""Vary the approach feedback on a development slice to distinguish haste from alignment."""

import csv
from multiprocessing import get_context

import torch

from experiments.handoff.approach import THRESHOLD, direction, line_up
from experiments.handoff.batch import Batch
from experiments.handoff.common import ROOT, actor, missions, weights


def velocity(x, mode):
    d = direction(x, "track")
    p = x[..., 6:8] - x[..., 11:13]
    sx = (p[..., 0] - x[..., 4]).sign()
    side = p[..., 1]
    if mode == "diag":
        d[..., 0] += (-p[..., 0] * sx - 0.30).clamp_min(0) * sx
    elif mode == "steep":
        d[..., 0] -= 0.07 * sx
    elif mode == "flat":
        d[..., 0] += 0.10 * sx
    elif mode == "smooth":
        d[..., 0] = (
            0.12 + 0.7 * (-p[..., 0] * sx - 0.20).clamp_min(0) + (0.32 - 5 * side.abs()).clamp_min(0)
        ) * sx
    elif mode == "lead":
        d[..., 1] -= x[..., 9] * 0.45
    elif mode == "boost":
        d[..., 1] -= side * 0.6
    return d


@torch.no_grad()
def run(job):
    r, mode = job
    torch.set_num_threads(1)
    b = Batch(r, 100)
    base = weights("baseline")
    gate = torch.zeros(b.n, b.k, dtype=torch.bool)
    for t in range(b.steps):
        x = b.obs
        if t % 10 == 0:
            p = x[..., 6] - x[..., 11]
            gate |= p * (p - x[..., 4]).sign() > THRESHOLD
        d = velocity(x, mode)
        approach = line_up(x, d)
        if mode in ("split", "blend", "push"):
            z = x[..., :11].clone()
            z[..., 4:6] = -d
            learner = actor(z, base)
            if mode == "split":
                approach = torch.where(
                    (x[..., 6:8].norm(dim=-1) < 0.26).unsqueeze(-1), learner, approach
                )
            elif mode == "push":
                approach = torch.where(
                    (x[..., 6:8].norm(dim=-1) < 0.26).unsqueeze(-1), approach, learner
                )
            else:
                approach = 0.75 * approach + 0.25 * learner
        u = torch.where(gate[..., None], actor(x[..., :11], base), approach)
        b.step(u)
    return (
        r["id"],
        mode,
        int(b.stopped.sum()),
        int((b.cross > 0).sum()),
        int(torch.where(b.cross > 0, b.cross, 300).sum()),
    )


if __name__ == "__main__":
    rows = [
        r
        for r in missions("doorway", "dev")
        if r["faults"] in ("healthy", "frozen|closest|step:0|perm", "random|closest|step:0|perm")
        and "mirror=0" in r["geometry"]
    ]
    with get_context("spawn").Pool(5) as pool, (ROOT / "pace_dev.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "mode", "delivered", "entry", "capped_time"])
        for row in pool.imap_unordered(
            run,
            [
                (r, mode)
                for r in rows
                for mode in (
                    "base",
                    "diag",
                    "steep",
                    "flat",
                    "smooth",
                    "lead",
                    "boost",
                    "split",
                    "blend",
                    "push",
                )
            ],
        ):
            writer.writerow(row)
            f.flush()
