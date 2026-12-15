"""Measure quality of delivery on the locked effort panel, with no policy updates."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch
from vmas.simulator.utils import LINE_MIN_DIST

from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.batch import Batch
from experiments.handoff.common import script, weights
from experiments.longrun import score
from experiments.matched import run
from experiments.passage.effort import OUT, N, effort, panel

POLICIES = (
    "rear",
    "clear",
    "align",
    "radial",
    "strong",
    "near",
    "gru8",
    "res_contact",
    "plain",
    "mapush",
    "residual",
    "distill",
    "script",
    "dagger",
)
DEST = OUT / "passage"


class MeasuredBatch(Batch):
    def _physics(self, u):
        # Measure drive before the integrator mutates the applied force.
        self.drive = u.square().sum((1, 2))
        super()._physics(u)


def wall_gap(b):
    # Match the overlap tolerance used by VMAS for square crates and circular posts.
    pkg = b.pkg
    assert pkg.shape.length == pkg.shape.width and not pkg.rotatable
    outside = ((b.wall - pkg.state.pos[:, None]).abs() - pkg.shape.length / 2).clamp_min(0)
    return (outside.norm(dim=-1) - b.radius[: -b.k] - LINE_MIN_DIST).amin(1)


def policy(b, i, arm):
    if arm == "align":
        from experiments.passage.alignment import Alignment

        return Alignment(b), -1
    if arm == "script":
        return script, -1
    if arm in ("near", "strong", "rear", "clear", "radial"):
        # Clearance equals half the crate length plus the post radius.
        threshold = 0.20 if arm == "clear" else THRESHOLD
        mode = "rear" if arm == "clear" else arm
        model = Tracker(weights("baseline"), threshold, contact=True)
        model.reset(b)

        def act(state):
            u = model.act(state)
            return effort(state.obs, model.release > 0, u, mode)[0]

        return act, -1
    seed = i % 5
    if arm == "gru8":
        m = score.load("doorway", "gru", seed, 32)[0]
    else:
        m = run.load("doorway", arm, seed, 64)[0]
    m.reset(b)
    return m.act, seed


@torch.no_grad()
def measure(job):
    i, condition, row, arm = job
    torch.set_num_threads(1)
    b = MeasuredBatch(row, N)
    act, seed = policy(b, i, arm)
    assert (wall_gap(b) >= 0).all()
    origin = b.pkg.state.pos.clone()
    last = origin.clone()
    names = (
        "touch_steps",
        "contacts",
        "longest",
        "deep_steps",
        "crate_path",
        "fleet_path",
        "drive",
        "reverse",
        "retreat",
        "away_after",
        "blocked",
        "scrub",
        "closest_gap",
    )
    v = {name: torch.zeros(N) for name in names}
    v["closest_gap"].fill_(100)
    streak = torch.zeros(N)
    for t in range(b.steps):
        live = ~b.stopped
        box = b.pkg.state.pos.clone()
        pos = b.pos.clone()
        beyond = b.scn.crate_through_door()
        old_distance = (box - b.pkg.goal.state.pos).norm(dim=-1)
        b.step(act(b))
        gap = wall_gap(b)
        hit = live & (gap < 0)
        v["closest_gap"] = torch.minimum(v["closest_gap"], torch.where(live, gap, 100.0))
        v["contacts"] += hit & (streak == 0)
        streak = (streak + 1) * hit
        v["longest"] = torch.maximum(streak, v["longest"])
        v["touch_steps"] += hit
        v["deep_steps"] += live & (gap < -LINE_MIN_DIST)
        last[live] = b.pkg.state.pos[live]
        shift = b.pkg.state.pos - box
        speed = shift.norm(dim=-1)
        v["crate_path"] += live * speed
        v["fleet_path"] += live * (b.pos - pos).norm(dim=-1).sum(1)
        v["drive"] += live * b.drive
        v["reverse"] += live * (-shift[:, 0] * b.scn.sx).clamp_min(0)
        v["retreat"] += live & beyond & ~b.scn.crate_through_door()
        v["away_after"] += (
            live & beyond & ((b.pkg.state.pos - b.pkg.goal.state.pos).norm(dim=-1) > old_distance)
        )
        v["blocked"] += hit & (speed < 0.001)
        v["scrub"] += hit * speed
        if b.stopped.all():
            break
    v["net"] = (last - origin).norm(dim=1)
    d = dict(
        root=i,
        condition=condition,
        arm=arm,
        seed=seed,
        initial=b.hash,
        mission=row["id"],
        finish=b.finish.tolist(),
        cross=b.cross.tolist(),
        **{k: v0.tolist() for k, v0 in v.items()},
    )
    target = DEST / f"{i:02}_{condition}_{arm}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, separators=(",", ":")))
    tmp.replace(target)
    return target.name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--arms", nargs="+", choices=POLICIES, default=POLICIES)
    args = p.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    jobs = [(i, c, row, a) for i, c, row in panel() for a in args.arms]
    t = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for k, _ in enumerate(pool.map(measure, jobs), 1):
            if k % 40 == 0:
                print(k, len(jobs), round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    main()
