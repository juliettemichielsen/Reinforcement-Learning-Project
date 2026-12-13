"""Where are timeouts after crossing? Probe actuator saturation and target distance on dev."""

import csv
from multiprocessing import get_context

import torch

from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.batch import Batch
from experiments.handoff.common import ROOT, actor, missions, weights


@torch.no_grad()
def probe(job):
    r, mode = job
    torch.set_num_threads(1)
    b = Batch(r, 100)
    m = Tracker(weights("baseline"), THRESHOLD)
    m.reset(b)
    for t in range(b.steps):
        x = b.obs
        u = m.act(b)
        active = (m.release > 0).unsqueeze(-1)
        if mode == "strong":
            u = torch.where(active, (1.8 * u).clamp(-1, 1), u)
        if mode == "max":
            u = (1.8 * u).clamp(-1, 1)
        if mode == "contact":
            u = torch.where(active, u, (1.8 * u).clamp(-1, 1))
        if mode in ("longer", "shorter", "pull_out"):
            z = x[..., :11].clone()
            if mode == "pull_out":
                p = x[..., 6] - x[..., 11]
                sx = (p - x[..., 4]).sign()
                z[..., 4] -= (0.35 - p * sx).clamp(0, 0.3) * sx
            else:
                z[..., 4:6] *= 1.7 if mode == "longer" else 0.6
            u = torch.where(active, actor(z, m.base), u)
        b.step(u)
    ds = (b.pkg.state.pos - b.pkg.goal.state.pos).norm(dim=1)
    dx = b.pkg.state.pos[:, 0] * b.scn.sx
    cases = (b.cross > 0) & ~b.stopped
    return [
        r["id"],
        mode,
        int(b.stopped.sum()),
        int((b.cross > 0).sum()),
        int(cases.sum()),
        int((cases & (dx < 0.2)).sum()),
        int((cases & (ds < 0.4)).sum()),
        int((cases & (b.cross >= 200)).sum()),
        int(b.cross[cases].sum()),
        int((b.cross * b.stopped).sum()),
        int(b.finish.sum()),
    ]


if __name__ == "__main__":
    rows = [
        r
        for r in missions("doorway", "dev")
        if r["faults"] in ("healthy", "frozen|closest|step:0|perm", "random|closest|step:0|perm")
        and "mirror=0" in r["geometry"]
    ]
    with get_context("spawn").Pool(5) as pool, (ROOT / "finish_dev.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "mode",
                "delivered",
                "entry",
                "fail_after_entry",
                "wedged",
                "close",
                "late",
                "sum_fail_cross",
                "sum_hit_cross",
                "sum_finish",
            ]
        )
        for row in pool.imap_unordered(
            probe,
            [
                (r, mode)
                for r in rows
                for mode in ("base", "strong", "max", "contact", "longer", "shorter", "pull_out")
            ],
        ):
            writer.writerow(row)
            f.flush()
