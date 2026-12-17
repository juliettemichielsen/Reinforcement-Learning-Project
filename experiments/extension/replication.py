"""Aggregate eight policies per independent pusher and audit the paired spatial control."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.extension import forks, pushers
from experiments.extension.recognition import ARMS
from experiments.extension.report import read
from experiments.handoff.report import save
from experiments.longrun.report import digest

OUT = Path("results/recovery")
METRICS = ("delivery", "entry", "wall", "drive", "success_steps")
GROUPS = ("all", "healthy", "faulted", "opposing start", "two")


def spatial(source, actor, model):
    counts = defaultdict(int)
    for i in range(60):
        trial = forks.load(source / "results/pushers" / actor / f"s{i:03}.npz")
        assert trial["model"] == model
        for condition in ("healthy", "opposed"):
            ref = condition + "_rear_"
            for arm in ("rear", "rotate"):
                key = f"{condition}_{arm}_"
                for field in ("initial", "early"):
                    assert trial[key + field] == trial["healthy_rear_" + field]
                assert trial[key + "decision"] == trial[ref + "decision"]
                np.testing.assert_array_equal(trial[key + "victim"], trial[ref + "victim"])
                finish = trial[key + "finish"]
                assert finish.shape == (forks.N,)
                use = (
                    trial[key + "victim"] >= 0
                    if condition == "opposed"
                    else np.ones_like(finish, bool)
                )
                counts[condition, arm, "attempts"] += int(use.sum())
                counts[condition, arm, "delivered"] += int(((finish > 0) & use).sum())
    for condition in ("healthy", "opposed"):
        for arm in ("rear", "rotate"):
            yield {
                "actor": actor,
                "condition": condition,
                "arm": arm,
                "attempts": counts[condition, arm, "attempts"],
                "delivered": counts[condition, arm, "delivered"],
            }


def summarize(source):
    actors = set()
    paired = []
    groups = defaultdict(list)
    for seed in pushers.SEEDS:
        actor = pushers.name(seed, False)
        run = source / "runs" / actor
        model = digest(run / "policy.pt")
        stamp = json.loads((run / "verified.json").read_text())
        assert stamp == {"seed": seed, "frames": 20000000, "model": model}
        assert model not in actors
        actors.add(model)
        root = source / forks.ROOT / "full" / actor
        assert (root / "pusher.sha256").read_text().strip() == model
        rows = read(root / "benchmark/summary.csv")
        for row in rows:
            assert row["actor"] == actor
            if row["group"] in GROUPS:
                groups[row["split"], row["group"], row["arm"]].append(row)
        paired.extend(spatial(source, actor, model))

    for split, count in (("test", 528), ("heldout", 48)):
        for arm in ARMS:
            assert all(int(r["rows"]) == count for r in groups[split, "all", arm])
            assert len(groups[split, "all", arm]) == len(actors)
    means, individual = [], []
    for (split, group, arm), group_rows in sorted(groups.items()):
        assert len(group_rows) == len({r["actor"] for r in group_rows}) == len(actors)
        assert len({r["episodes"] for r in group_rows}) == 1
        for row in group_rows:
            assert int(row["episodes"]) == forks.N * int(row["rows"])
            individual.append(row)
        means.append(
            dict(
                split=split,
                group=group,
                arm=arm,
                pushers=len(actors),
                attempts_per_pusher=group_rows[0]["episodes"],
                **{k: mean(float(r[k]) for r in group_rows) for k in METRICS},
            )
        )
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT, "by_pusher.csv", individual)
    save(OUT, "benchmark.csv", means)
    save(OUT, "spatial.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", type=Path, default=Path("."), help="Root with runs/ and results/"
    )
    summarize(parser.parse_args().source)
