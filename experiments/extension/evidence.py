"""Summaries for completed supervision and independent-pusher recovery studies."""

import argparse
import json
from collections import defaultdict
from statistics import mean

import numpy as np

from experiments.extension import budget, forks, pushers
from experiments.extension.recognition import ARMS, KINDS
from experiments.extension.report import read
from experiments.handoff.common import missions
from experiments.handoff.report import save
from experiments.longrun.report import digest, records
from experiments.longrun.score import panel
from experiments.matched import train


def sustained(curve, target=90, k=4):
    return next((i for i in range(k, len(curve) + 1) if min(curve[i - k : i]) >= target), None)


def supervision():
    dest = budget.ROOT
    result = []
    starts = {}
    dev = panel("corner")
    allrows = missions("corner", ["test", "heldout"])
    for arm in budget.ARMS:
        for seed in range(5):
            for cap in budget.CAPS:
                root = dest / arm / f"s{seed}" / str(cap)
                totals = json.loads((root / "done.json").read_text())
                assert totals["labels"] == cap and totals["scheduled"] == 16000000
                log = list(records(root / "progress.jsonl"))
                assert len(log) == 400 and [x["labels"] for x in log] == budget.allocation(cap)
                curve = []
                for j in range(1, 65):
                    xs = list(records(root / f"eval{j:02}.jsonl"))
                    expected = dev + allrows if j == 64 else dev
                    assert [x["id"] for x in xs] == [x["id"] for x in expected]
                    sha = digest(root / f"c{j:02}.pt")
                    for x, r in zip(xs, expected, strict=True):
                        assert (x["seed"], x["arm"], x["index"], x["model"], x["split"]) == (
                            seed,
                            arm,
                            j,
                            sha,
                            r["split"],
                        )
                        assert x["initial"] == starts.setdefault(x["id"], x["initial"])
                        assert x["episodes"] == (32 if r["split"] == "dev" else 100)
                    curve.append(sum(x["delivered"] for x in xs[:8]) * 100 / 256)
                reach = sustained(curve)
                cut = next((i for i, j in train.marks("corner").items() if j == reach), None)
                result.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "cap": cap,
                        **totals,
                        "seconds": log[-1]["seconds"],
                        "reached": bool(cut),
                        "steps_to_target": cut * 40000 if cut else None,
                        "labels_to_target": sum(x["labels"] for x in log[:cut]) if cut else None,
                        "queries_to_target": sum(x["queries"] for x in log[:cut]) if cut else None,
                        **{
                            split: mean(x["delivered"] for x in xs if x["split"] == split)
                            for split in ("test", "heldout")
                        },
                    }
                )
    save(dest, "efficiency.csv", result)


def crossed(x, draws=10000):
    # All conditions and methods remain paired for each actor and reset.
    actors, resets = x.shape
    rng = np.random.default_rng(81973)
    a = rng.integers(actors, size=(draws, actors, 1))
    r = rng.integers(resets, size=(draws, 1, resets))
    low, high = np.quantile(x[a, r].mean((1, 2)), [0.025, 0.975])
    return {"estimate": float(x.mean()), "low": float(low), "high": float(high)}


def differences(root, panel, n):
    rows = read(root / "scores" / panel / "closed_loop.csv")
    scores = {
        (r["arm"], r["condition"], int(r["index"])): 100 * int(r["delivered"]) / int(r["n"])
        for r in rows
    }
    assert len(rows) == len(scores) == len(ARMS) * n * 3
    tests = {}
    for arm in ARMS:
        if arm == "history":
            continue

        def gap(c, arm=arm):
            return np.array([scores["history", c, i] - scores[arm, c, i] for i in range(n)])

        h = gap("healthy")
        fault = (gap("early") + gap("late")) / 2
        tests[arm, "healthy_pp"] = h
        tests[arm, "opposed_pp"] = fault
        tests[arm, "interaction_pp"] = fault - h
    det = read(root / (panel + "_recognition.csv"))
    assert len(det) == n * len(KINDS) * 2
    for k in ("auc", "recall", "healthy_alarm"):
        data = defaultdict(list)
        for row in det:
            data[row["kind"], row["seed"]].append(float(row[k]))
        seeds = sorted({r["seed"] for r in det})
        assert len(seeds) == n
        for kind in KINDS[1:]:
            tests[kind, k] = np.array(
                [mean(data["history", s]) - mean(data[kind, s]) for s in seeds]
            )
    return tests


def recovery(panel):
    dest = forks.ROOT / "full"
    n = forks.PANELS[panel][1]
    roots = [dest / pushers.name(s, False) for s in pushers.SEEDS]
    assert len({(root / "pusher.sha256").read_text() for root in roots}) == len(roots)
    values = [differences(root, panel, n) for root in roots]
    save(
        dest,
        panel + "_contrasts.csv",
        [
            {"reference": arm, "metric": k, **crossed(np.stack([d[arm, k] for d in values]))}
            for arm, k in values[0]
        ],
    )
    save(
        dest,
        panel + "_by_pusher.csv",
        [
            {"actor": root.name, "reference": a, "metric": k, "delta": float(x.mean())}
            for root, d in zip(roots, values, strict=True)
            for (a, k), x in d.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=["supervision", "pilot", "confirm"])
    a = p.parse_args()
    if a.study == "supervision":
        supervision()
    else:
        recovery(a.study)
