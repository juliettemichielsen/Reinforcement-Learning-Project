"""Stratify the MAPush transfer by planner path. Rebuild only the seeded initial scenes."""

import csv
import json
from collections import Counter, defaultdict

import torch

from experiments.handoff.batch import Batch
from experiments.handoff.common import ROOT, SIZE, missions
from experiments.handoff.planner import plan


def masks():
    torch.set_num_threads(1)
    result = {}
    for name in SIZE:
        for r in missions(name, "test"):
            if r["faults"] != "healthy" or "a0.00" not in r["id"]:
                continue
            b = Batch(r, 100)
            paths = plan(b, audit=True)
            key = (name, r["geometry"], str(r["seed"]))
            result[key] = (
                b.hash,
                ["fallback" if i < 0 else "direct" if i == 0 else "rrt" for i in paths],
            )
    return result


def record():
    result = masks()
    path = ROOT / "planner_masks.csv"
    with path.open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["setting", "geometry", "layout", "initial", "paths"])
        for key, (digest, paths) in sorted(result.items()):
            w.writerow([*key, digest, " ".join(paths)])
    for name in SIZE:
        print(
            name,
            Counter(path for key, (_, paths) in result.items() if key[0] == name for path in paths),
        )


def summarize():
    with (ROOT / "planner_masks.csv").open() as f:
        groups = {
            (r["setting"], r["geometry"], r["layout"]): (r["initial"], r["paths"].split())
            for r in csv.DictReader(f)
        }
    counts = defaultdict(Counter)
    with (ROOT / "tables" / "missions.csv").open() as source:
        for r in csv.DictReader(source):
            if r["arm"] not in (
                "mapush",
                "adaptive",
                "plain",
                "dagger",
                "residual",
                "contact",
                "distill",
                "near",
            ):
                continue
            name = r["setting"]
            digest, paths = groups[name, r["geometry"], r["layout"]]
            assert digest == r["initial"]
            d = json.loads(
                (
                    ROOT / "scores" / name / r["arm"] / ("s" + r["seed"]) / (r["id"] + ".json")
                ).read_text()
            )
            for path, c, t in zip(paths, d["cross"], d["finish"]):
                counter = counts[name, r["split"], r["arm"], r["seed"], path]
                counter["n"] += 1
                counter["entry"] += c > 0
                counter["hit"] += t > 0
    with (ROOT / "tables" / "planner.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["setting", "split", "arm", "seed", "path", "episodes", "entry", "delivery"])
        for key, v in sorted(counts.items()):
            w.writerow([*key, v["n"], 100 * v["entry"] / v["n"], 100 * v["hit"] / v["n"]])


if __name__ == "__main__":
    import sys

    record() if "--record" in sys.argv else summarize()
