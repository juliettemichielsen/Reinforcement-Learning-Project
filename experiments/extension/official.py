"""Evaluate frozen selective controllers on the original eight-robot doorway manifest."""

import argparse
from collections import defaultdict
from statistics import mean

import numpy as np
import torch

from experiments.extension.forks import ROOT, N, load
from experiments.extension.recognition import ARMS
from experiments.extension.selective import execute, read_model, run
from experiments.handoff import report as old
from experiments.handoff.common import missions
from experiments.longrun.report import digest
from experiments.longrun.score import panel


def trial(job):
    root, dest, row, arm, gain = job
    torch.set_num_threads(1)
    state = read_model(root)
    result = run(row, root.name, state, arm, gain)
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(
            f, **result, mission=row["id"], model=digest(root / "model.pt"), arm=arm, gain=gain
        )
    dest.with_suffix(".tmp").replace(dest)
    return 1


def evaluate(root, workers, smoke=False):
    folder = root / ("dev_check" if smoke else "benchmark")
    folder.mkdir(exist_ok=True, parents=True)
    rows = panel("doorway")[:4] if smoke else missions("doorway", ["test", "heldout"])
    arms = ("rear", "history") if smoke else ARMS
    assert smoke or len(rows) == 576
    gain = float((root / "constant.txt").read_text())
    model = digest(root / "model.pt")
    todo = [
        (root, folder / f"{arm}_{i:03}.npz", r, arm, gain)
        for arm in arms
        for i, r in enumerate(rows)
    ]
    pending = [t for t in todo if not t[1].is_file()]
    if pending:
        print(sum(execute(workers, trial, pending)), "new mission batches")
    starts = {}
    table = []
    for arm in arms:
        data = {}
        for i, r in enumerate(rows):
            d = load(folder / f"{arm}_{i:03}.npz")
            assert (d["mission"], d["model"], d["arm"], d["gain"]) == (r["id"], model, arm, gain)
            assert d["initial"] == starts.setdefault(r["id"], d["initial"])
            assert d["triggers"].shape == (1 + r["faults"].count(";"), N)
            finish, wall, drive = d["out"].T
            data[r["id"]] = {
                "initial": str(d["initial"]),
                "model": model,
                "episodes": N,
                "arm": arm,
                "seed": root.name,
                "finish": finish,
                "delivered": int((finish > 0).sum()),
                "cross": d["cross"],
                "crossed": int((d["cross"] > 0).sum()),
                "triggers": d["triggers"],
                "wall": float(wall.mean()),
                "drive": float(drive.mean()),
            }
        twins = {old.twinspec(r): data[r["id"]] for r in rows if r["faults"] == "healthy"}
        summary = defaultdict(list)
        for r in rows:
            d = data[r["id"]]
            item = old.summarize(r, d, twins[old.twinspec(r)])
            item.update(wall=d["wall"], drive=d["drive"])
            for g in old.groups("doorway", r):
                summary[r["split"], g].append(item)
        for (split, g), items in summary.items():
            table.append(
                {
                    "split": split,
                    "group": g,
                    "arm": arm,
                    "actor": root.name,
                    **old.aggregate(items),
                    "wall": mean(x["wall"] for x in items),
                    "drive": mean(x["drive"] for x in items),
                }
            )
    old.save(folder, "summary.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor", default="baseline")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not args.actor.replace("_", "").isalnum():
        parser.error("actor must name one trained pusher")
    evaluate(ROOT / ("smoke" if args.smoke else "full") / args.actor, args.workers, args.smoke)
