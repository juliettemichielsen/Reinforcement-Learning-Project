"""Paired component removals on dev. The trained parameters never change."""

import argparse
import csv
from functools import lru_cache
from multiprocessing import get_context

import torch

from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.batch import Batch
from experiments.handoff.common import ROOT, SIZE, actor, missions, routed
from experiments.handoff.evaluate import checkpoint
from experiments.handoff.policies import restore


@lru_cache(maxsize=8)
def model(name, version, seed):
    return restore(checkpoint(name, version, seed), name, version)


@torch.no_grad()
def check(job):
    row, seed, condition, contact = job
    torch.set_num_threads(1)
    name = row["env"]
    before, after = ("contact_bc", "contact") if contact else ("filtered", "adaptive")
    m = model(name, before if condition == "imitation" else after, seed)
    b = Batch(row, 100)
    m.reset(b)
    rule = Tracker(m.base, THRESHOLD, contact=contact)
    if name == "doorway":
        rule.reset(b)
    hold = torch.zeros((b.n, b.k), dtype=torch.long)
    for t in range(b.steps):
        if condition == "rule":
            u = rule.act(b) if name == "doorway" else actor(routed(b.obs, name), m.base)
        else:
            if t % 10 == 0:
                m.decide(b, False)
                if condition == "no_offset":
                    m.command[..., :2].zero_()
                if condition == "fixed_switch":
                    x = b.obs
                    p = x[..., 6] - x[..., 11]
                    if name == "doorway":
                        go = p * (p - x[..., 4]).sign() > THRESHOLD
                    else:
                        go = p * (x[..., 0] + x[..., 11]).sign() >= -0.2
                    hold[(hold == 0) & go & ~b.stopped[:, None]] = b.t + 1
                    m.release = hold.clone()
            u = m.drive(b)
        b.step(u)
        if b.stopped.all():
            break
    return (row["id"], name, seed, condition, b.hash, int((b.cross > 0).sum()), int(b.stopped.sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--contact", action="store_true")
    args = p.parse_args()
    rows = [
        r
        for name in (["doorway"] if args.contact else SIZE)
        for r in missions(name, "dev")
        if r["faults"] in ("healthy", "frozen|closest|step:0|perm", "random|closest|step:0|perm")
    ]
    jobs = [
        (row, seed, arm, args.contact)
        for row in rows
        for arm in [
            "rule",
            "imitation",
            "no_offset",
            "fixed_switch",
            "contact" if args.contact else "adaptive",
        ]
        for seed in (args.seeds[:1] if arm == "rule" else args.seeds)
    ]
    out = ROOT / ("contact_dev.csv" if args.contact else "ablation_dev.csv")
    columns = ["id", "setting", "seed", "condition", "initial", "crossed", "delivered"]
    if out.exists():
        with out.open() as f:
            done = {(r["id"], int(r["seed"]), r["condition"]) for r in csv.DictReader(f)}
        jobs = [j for j in jobs if (j[0]["id"], *j[1:3]) not in done]
    with get_context("spawn").Pool(args.workers) as pool, out.open("a", newline="") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(columns)
        for i, result in enumerate(pool.imap_unordered(check, jobs), 1):
            writer.writerow(result)
            if i % 50 == 0:
                print(i, len(jobs), flush=True)
                file.flush()
    print("COMPLETE")
