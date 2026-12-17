"""Retrain contact residual PPO and plain MAPPO on five independent doorway pushers."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
from multiprocessing import get_context
from pathlib import Path

from experiments.after_fault.benchmark import Rear
from experiments.database.train import MANIFEST
from experiments.extension import pushers, verify
from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.common import missions, weights
from experiments.handoff.report import groups, save
from experiments.longrun import score
from experiments.longrun.report import digest, validate
from experiments.matched import run, train

OUT = Path("results/extension/contact_pushers")
BASE = Path("runs/baseline/policy.pt")
LEARNED = ("res_contact", "plain")
FIXED = {"contact": Tracker, "rear": Rear}


def prepare(seed):
    source = Path("runs") / pushers.name(seed, False)
    policy = source / "policy.pt"
    sha = digest(policy)
    assert json.loads((source / "verified.json").read_text()) == {
        "seed": seed,
        "frames": 20_000_000,
        "model": sha,
    }
    # The matched trainer reads its pusher and writes checkpoints relative to the working directory.
    folder = OUT / f"p{seed}"
    choices = [train.ROOT / "chosen" / "doorway" / f"{arm}.json" for arm in LEARNED]
    for dest in (BASE, Path(MANIFEST), *choices):
        src = policy if dest == BASE else dest
        target = folder / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(src.read_bytes())
        assert digest(target) == digest(src), target
    return sha


def evaluate(seed):
    with chdir(OUT / f"p{seed}"):
        # The checkpoint cache key omits the pusher, and a worker can handle several pushers.
        run.load.cache_clear()
        rows = missions("doorway", ["test", "heldout"])
        sha = digest(BASE)
        for arm in (*LEARNED, *FIXED):
            if arm in LEARNED:
                train.fit("doorway", arm, 0)
                model = run.load("doorway", arm, 0, 64)
                task, index = 0, 64
            else:
                model = FIXED[arm](weights("baseline"), THRESHOLD, contact=True), sha
                task, index = -1, 0
            dest = Path("scores") / arm
            dest.mkdir(parents=True, exist_ok=True)
            for i in range(0, len(rows), score.CHUNK):
                file = dest / f"p{i:03}.jsonl"
                if file.exists():
                    continue
                tmp = file.with_suffix(".tmp")
                with tmp.open("w") as f:
                    for row in rows[i : i + score.CHUNK]:
                        d = score.episode(row, arm, task, index, 100, loaded=model)
                        d.update(pusher=seed, pusher_sha=sha)
                        print(json.dumps(d, allow_nan=False), file=f)
                tmp.replace(file)
            print(seed, arm, "scored", flush=True)


def counts(root):
    rows = missions("doorway", ["test", "heldout"])
    starts, victims = {}, {}
    for seed in pushers.SEEDS:
        folder = root / f"p{seed}"
        base = folder / BASE
        sha = digest(base)
        teams = {}
        for arm in (*LEARNED, *FIXED):
            task, index, model = -1, 0, base
            if arm in LEARNED:
                fit = folder / train.folder("doorway", arm, 0)
                assert json.loads((fit / "done.json").read_text())["steps"] == 15_998_400
                task, index, model = 0, 64, fit / "c64.pt"
            teams[arm] = validate(
                "doorway",
                arm,
                task,
                rows,
                starts,
                file=folder / "scores" / arm,
                model=model,
                index=index,
            )
        totals = {panel: Counter() for panel in verify.DOORWAY_PANELS}
        for row in rows:
            key = row["id"]
            delivered = {}
            for arm, team in teams.items():
                d = team[key]
                assert (d["pusher"], d["pusher_sha"]) == (seed, sha)
                if "|step:0|" in row["faults"] and ";" not in row["faults"]:
                    assert set(d["triggers"][0]) == {0}
                    assert d["victim"] == victims.setdefault(key, d["victim"])
                delivered[arm] = d["delivered"]
            for group in groups("doorway", row):
                panel = row["split"], group
                if panel in totals:
                    totals[panel].update(attempts=100, **delivered)
        for (split, group), values in totals.items():
            yield dict(pusher=seed, split=split, group=group, **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions by removing -O")
    fingerprints = {prepare(seed) for seed in pushers.SEEDS}
    assert len(fingerprints) == 5 and digest(BASE) not in fingerprints
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("spawn"), initializer=score.init
    ) as pool:
        list(pool.map(evaluate, pushers.SEEDS))
    data = list(counts(OUT))
    paired = list(verify.contact_differences(data))
    save(OUT, "contact_pusher_counts.csv", data)
    save(OUT, "contact_pusher_paired.csv", paired)


if __name__ == "__main__":
    main()
