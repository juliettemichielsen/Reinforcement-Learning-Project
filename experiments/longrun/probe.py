"""Small dev-only recovery intervention sweep in one mirror."""

from multiprocessing import get_context

import torch

from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.batch import Batch
from experiments.handoff.common import actor, missions, weights


@torch.no_grad()
def probe(job):
    r, mode = job
    torch.set_num_threads(1)
    b = Batch(r, 100)
    rule = Tracker(weights("baseline"), THRESHOLD, contact=True)
    rule.reset(b)
    for t in range(b.steps):
        u = rule.act(b)
        x = b.obs
        seen = rule.release > 0
        togoal = -x[..., 4:6]
        g = togoal / (togoal.norm(dim=-1, keepdim=True) + 1e-6)
        close = x[..., 6:8].norm(dim=-1) < 0.26
        if mode == "drive":
            v = (u + g * 0.4).clamp(-1, 1)
        if mode == "drive2":
            v = (u + g * 0.8).clamp(-1, 1)
        if mode == "direct":
            v = g.clamp(-1, 1)
        if mode == "strong":
            v = (u * 1.6).clamp(-1, 1)
        if mode == "early":
            v = (u + g * 0.35 * (~seen[..., None])).clamp(-1, 1)
        if mode == "late":
            v = (u + g * 0.50 * seen[..., None]).clamp(-1, 1)
        if mode == "long":
            z = x[..., :11].clone()
            z[..., 4:6] *= 1.7
            v = torch.where(seen[..., None], actor(z, rule.base), u)
        if mode == "base":
            v = u
        b.step(torch.where(close[..., None], v, u))
    return r["faults"].split("|")[0], mode, int(b.stopped.sum()), int((b.cross > 0).sum())


if __name__ == "__main__":
    import statistics
    from collections import defaultdict

    vals = defaultdict(list)
    rows = [
        r
        for r in missions("doorway", "dev")
        if "mirror=0" in r["geometry"] and r["faults"] in ("healthy", "adversarial|closest|step:0|perm")
    ]
    with get_context("spawn").Pool(5) as pool:
        for f, m, a, c in pool.imap_unordered(
            probe,
            [
                (r, m)
                for r in rows
                for m in ("base", "drive", "drive2", "direct", "strong", "early", "late", "long")
            ],
        ):
            vals[f, m].append((a, c))
    for k, v in sorted(vals.items()):
        print(k, *(round(statistics.mean(z), 2) for z in zip(*v)))
