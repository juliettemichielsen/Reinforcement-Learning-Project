"""Is entry timing limiting delivery? Dev intervention over fixed alignment."""

import csv
from multiprocessing import get_context

import torch

from experiments.handoff.approach import direction, line_up
from experiments.handoff.batch import Batch
from experiments.handoff.common import ROOT, actor, missions, weights


@torch.no_grad()
def probe(job):
    r, threshold = job
    torch.set_num_threads(1)
    b = Batch(r, 100)
    base = weights("baseline")
    gate = torch.zeros(b.n, b.k, dtype=torch.bool)
    for t in range(b.steps):
        x = b.obs
        if t % 10 == 0:
            p = x[..., 6] - x[..., 11]
            gate |= p * (p - x[..., 4]).sign() > threshold
        u = torch.where(gate[..., None], actor(x[..., :11], base), line_up(x, direction(x, "track")))
        b.step(u)
    return r["id"], threshold, int((b.cross > 0).sum()), int(b.stopped.sum())


if __name__ == "__main__":
    rows = [
        r
        for r in missions("doorway", "dev")
        if r["faults"] in ["healthy", "frozen|closest|step:0|perm", "random|closest|step:0|perm"]
    ]
    with get_context("spawn").Pool(5) as pool, open(ROOT / "thresholds_dev.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["id", "threshold", "crossed", "delivered"])
        for item in pool.imap_unordered(
            probe, [(r, t) for r in rows for t in [-0.10, 0.0, 0.10, 0.20]]
        ):
            w.writerow(item)
            f.flush()
