"""Score fixed and trained policies on Juliette's original rows. Atomic, restartable per mission."""

import argparse
import hashlib
import json
import os
import time
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import torch

from experiments.handoff.batch import Batch
from experiments.handoff.common import ROOT, SIZE, fixed, missions, weights

FIXED = ("script", "teacher", "route", "plain")


def checkpoint(name, arm, seed):
    if arm == "plain":
        return Path(f"runs/k_{name}_r{SIZE[name]}_plain_s{seed}/policy.pt")
    if arm in FIXED or arm in ("track", "near"):
        return Path("runs/baseline/policy.pt")
    return ROOT / "models" / name / arm / f"s{seed}.pt"


@lru_cache(maxsize=16)
def load(name, arm, seed):
    path = checkpoint(name, arm, seed)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if arm in ("track", "near"):
        from experiments.handoff.approach import THRESHOLD, Tracker

        return Tracker(weights("baseline"), THRESHOLD, contact=arm == "near"), digest
    if arm in FIXED:
        return weights(path.parent.name), digest
    from experiments.handoff.policies import restore

    return restore(path, name, arm), digest


@torch.no_grad()
def score(job):
    row, arm, seed, episodes, path = job
    model, sha = load(row["env"], arm, seed)
    b = Batch(row, episodes)
    if arm not in FIXED:
        model.reset(b)
    for t in range(b.steps):
        action = fixed(b, arm, model) if arm in FIXED else model.act(b)
        b.step(action)
        if b.stopped.all():
            break
    triggers = b.scn.trigger_step.clone()
    triggers[(b.finish[:, None] > 0) & (triggers >= b.finish[:, None])] = -1
    d = {
        "id": row["id"],
        "split": row["split"],
        "arm": arm,
        "seed": seed,
        "model": sha,
        "initial": b.hash,
        "episodes": episodes,
        "delivered": int(b.stopped.sum()),
        "crossed": int((b.cross > 0).sum()),
        "finish": b.finish.tolist(),
        "cross": b.cross.tolist(),
        "triggers": triggers.T.tolist(),
        "victim": b.scn.fault_robot.T.tolist(),
    }
    if arm not in FIXED and getattr(model, "release", None) is not None:
        d["release"] = model.release.tolist()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, separators=(",", ":")))
    os.replace(tmp, path)
    return (arm, row["env"], seed, d["delivered"])


def worker():
    torch.set_num_threads(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", nargs="+", choices=SIZE, default=list(SIZE))
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    p.add_argument(
        "--split", nargs="+", choices=["dev", "test", "heldout"], default=["test", "heldout"]
    )
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--screen", action="store_true", help="dev healthy and step-zero frozen/random only")
    p.add_argument("--out", default="scores")
    args = p.parse_args()
    if args.screen and args.split != ["dev"]:
        p.error("screens use dev")
    todo = []
    all_jobs = 0
    for name in args.env:
        rows = missions(name, args.split)
        if args.screen:
            rows = [
                r
                for r in rows
                if r["faults"]
                in ("healthy", "frozen|closest|step:0|perm", "random|closest|step:0|perm")
            ]
        for arm in args.arms:
            for seed in [-1] if arm in ("script", "teacher", "route", "track", "near") else args.seeds:
                folder = ROOT / args.out / name / arm / f"s{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256(checkpoint(name, arm, seed).read_bytes()).hexdigest()
                for row in rows:
                    path = folder / (row["id"] + ".json")
                    all_jobs += 1
                    if path.exists():
                        d = json.loads(path.read_text())
                        if d["episodes"] != args.episodes or d["model"] != digest:
                            raise RuntimeError(f"stale result {path}")
                    else:
                        todo.append((row, arm, seed, args.episodes, path))
    start = time.time()
    print("pending", len(todo), "of", all_jobs, flush=True)
    if not todo:
        return
    with get_context("spawn").Pool(args.workers, initializer=worker) as pool:
        for i, info in enumerate(pool.imap_unordered(score, todo), 1):
            if i % 50 == 0 or i <= 3 or i == len(todo):
                print(i, len(todo), round(time.time() - start, 1), *info, flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
