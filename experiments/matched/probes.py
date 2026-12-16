"""Frozen and learned controls on the locked development panel. No training or model selection."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

from experiments.handoff import report as old
from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.batch import Batch
from experiments.handoff.common import actor, routed, teacher, weights
from experiments.longrun.score import panel
from experiments.matched.run import load, teams
from experiments.matched.train import ROOT, build


@torch.no_grad()
def probe(job):
    name, arm, seed = job
    torch.set_num_threads(1)
    base = weights("baseline")
    trained = seed >= 0
    if trained:
        model, _ = load(name, arm, seed, 64)
    elif arm == "path":
        model = build(name, "mapush")
    counts = Counter()
    for row in panel(name):
        b = Batch(row, 32)
        if arm == "path" or trained:
            model.reset(b)
        if name == "doorway":
            rule = Tracker(base, THRESHOLD, contact=True)
            rule.reset(b)
        counts["episodes"] += b.n
        for t in range(b.steps):
            if b.stopped.all():
                break
            live = ~b.stopped
            prior = actor(routed(b.obs, name), base)
            ref = rule.act(b) if name == "doorway" else prior
            original = teacher(b, base) if name == "doorway" else prior
            if arm == "prior":
                u = prior
            elif arm == "teacher":
                u = original
            elif arm == "near":
                u = ref
            else:
                u = model.act(b)
            # Use pre-step signals and exclude robots whose actions are replaced.
            before = b.cross == 0
            close = b.obs[..., 6:8].norm(dim=-1) < 0.26
            target = original if arm in ("clone", "dagger", "teacher") else ref
            error = (u - target).square().mean(-1)
            blocked = (prior - ref).abs().amax(-1) > 0.5
            if arm in ("residual", "res_contact"):
                from experiments.handoff.policies import local

                nominal = prior if arm == "residual" else ref
                intended = nominal + 0.5 * model.command.tanh() * local(b.obs, name)[1]
                clipped = (intended.abs() > 1).any(-1)
            b.step(u)
            valid = live[:, None] & ~b.unforced
            counts["live_actions"] += int(valid.sum())
            counts["sse"] += float(error[valid].sum())
            for label, near in [("near", close), ("far", ~close)]:
                mask = valid & before[:, None] & near
                counts[label] += int(mask.sum())
                counts[label + "_blocked"] += int((mask & blocked).sum())
            if arm in ("residual", "res_contact"):
                counts["clipped"] += int((clipped & valid).sum())
        counts["delivery"] += int(b.stopped.sum())
        counts["miss"] += int(((b.cross == 0) & ~b.stopped).sum())

    def pct(a, b):
        return 100 * counts[a] / counts[b] if counts[b] else None

    return {
        "setting": name,
        "arm": arm,
        "seed": seed,
        "delivery": pct("delivery", "episodes"),
        "no_entry_fail": pct("miss", "episodes"),
        "actions": counts["live_actions"],
        "teacher_rmse": (counts["sse"] / counts["live_actions"]) ** 0.5,
        "clip_pct": pct("clipped", "live_actions") if arm in ("residual", "res_contact") else None,
        "unreachable_near": pct("near_blocked", "near"),
        "unreachable_far": pct("far_blocked", "far"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(n, a, -1) for n in ("doorway", "corner") for a in ("path", "prior")]
    jobs += [("doorway", "near", -1), ("doorway", "teacher", -1)]
    if not args.fixed:
        jobs += list(teams())
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(probe, jobs))
    out = ROOT / "tables"
    out.mkdir(exist_ok=True, parents=True)
    old.save(out, "fixed_probes.csv" if args.fixed else "probes.csv", results)
