"""Check actual post clearance and record MAPush planner strata for the same 100 test starts."""

from collections import Counter

import torch

from experiments.handoff.batch import Batch
from experiments.handoff.common import missions
from experiments.handoff.planner import plan
from experiments.handoff.report import save
from experiments.matched.train import ARMS, ROOT


def audit():
    torch.set_num_threads(1)
    masks = []
    for name in ARMS:
        counts = Counter()
        for r in missions(name, "test"):
            if r["faults"] != "healthy" or "a0.00" not in r["id"]:
                continue
            b = Batch(r, 100)
            half = torch.tensor([b.scn.package_length, b.scn.package_width]) / 2
            row = {"setting": name, "geometry": r["geometry"], "layout": r["seed"], "initial": b.hash}
            counts["starts"] += b.n
            for label, swept in (("old", False), ("swept", True)):
                points, k = plan(b, swept=swept)
                d = ((points[:, :, None] - b.wall[:, None]).abs() - half).clamp_min(0).norm(dim=-1)
                overlap = (d - b.radius[: -b.k]).amin((1, 2)) < -1e-5
                row[label + "_overlap"] = int(overlap.sum())
                counts[label + "_overlap"] += int(overlap.sum())
                counts[label + "_fallback"] += k
            paths = plan(b, swept=True, audit=True)
            row["paths"] = " ".join(
                "fallback" if i < 0 else "direct" if i == 0 else "rrt" for i in paths
            )
            masks.append(row)
        print(name, counts, flush=True)
    out = ROOT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    save(out, "paths.csv", masks)


if __name__ == "__main__":
    audit()
