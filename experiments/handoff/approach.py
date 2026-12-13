"""Local alignment probe. No geometry width, global pose, fault or teammate information."""

import torch

THRESHOLD = -0.10


def direction(x, variant="match"):
    q = x[..., 6:8] - x[..., 11:13]
    sx = (q[..., 0] - x[..., 4]).sign()
    ahead = q[..., 0] * sx
    lateral = q[..., 1]
    if variant == "match":
        aligned = (lateral.abs() < 0.075) | (ahead > -0.40)
        target = torch.where(aligned, 0.45, -0.35)
        return torch.stack([target * sx, torch.zeros_like(lateral)], -1) - q
    if variant == "track":
        # Aim through the wall after alignment. Reduce forward pressure during lateral error.
        return torch.stack([sx * (0.16 + (0.40 - 6 * lateral.abs()).clamp_min(0)), -1.7 * lateral], -1)
    if variant == "late":
        aligned = (lateral.abs() < 0.07) | (ahead > -0.20)
        target = torch.where(aligned, 0.45, -0.30)
        return torch.stack([target * sx, torch.zeros_like(lateral)], -1) - q
    raise ValueError(variant)


def line_up(x, vector):
    d = vector / (vector.norm(dim=-1, keepdim=True) + 1e-6)
    rel = -x[..., 6:8]
    behind = (rel * d).sum(-1, keepdim=True) < -0.12
    perp = torch.stack([-d[..., 1], d[..., 0]], -1)
    side = torch.sign((rel * perp).sum(-1, keepdim=True) + 1e-6)
    around = perp * side * 0.3 - d * 0.25
    push = -d * 0.15
    v = torch.where(behind, push, around) - rel
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
    v = torch.where(behind, v + d * 0.7, v)
    return v / (v.norm(dim=-1, keepdim=True) + 1e-6)


def estimate_cross(x):
    q = x[..., 6:8] - x[..., 11:13]
    return q[..., 0] * (q[..., 0] - x[..., 4]).sign() > 0


def probe(job):
    from experiments.handoff.batch import Batch
    from experiments.handoff.common import actor, weights

    row, variant = job
    torch.set_num_threads(1)
    b = Batch(row, 100)
    released = torch.zeros(b.n, b.k, dtype=torch.bool)
    base = weights("baseline")
    with torch.no_grad():
        for t in range(b.steps):
            x = b.obs
            if t % 10 == 0:
                released |= estimate_cross(x)
            d = direction(x, variant)
            action = torch.where(released[..., None], actor(x[..., :11], base), line_up(x, d))
            b.step(action)
    return {
        "id": row["id"],
        "arm": variant,
        "crossed": int((b.cross > 0).sum()),
        "delivered": int(b.stopped.sum()),
    }


if __name__ == "__main__":
    import csv
    from multiprocessing import get_context

    from experiments.handoff.common import ROOT, missions

    jobs = [
        (r, mode)
        for r in missions("doorway", "dev")
        if r["faults"] == "healthy"
        for mode in ("match", "track", "late")
    ]
    ROOT.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(4) as pool, open(ROOT / "approach_dev.csv", "w") as out:
        writer = csv.DictWriter(out, fieldnames=["id", "arm", "crossed", "delivered"])
        writer.writeheader()
        for row in pool.imap_unordered(probe, jobs):
            writer.writerow(row)
            out.flush()


def tracking_action(x, base, released, offset=None, contact=False):
    from experiments.handoff.common import actor

    d = direction(x, "track")
    if offset is not None:
        from experiments.handoff.policies import local

        d = d + 0.10 * offset.tanh() * local(x, "doorway")[1]
    approach = line_up(x, d)
    if contact:
        # Per-robot proximity switch. Each robot only knows its own noisy crate vector.
        z = x[..., :11].clone()
        z[..., 4:6] = -d
        close = x[..., 6:8].norm(dim=-1) < 0.26
        approach = torch.where(close[..., None], actor(z, base), approach)
    return torch.where(released[..., None], actor(x[..., :11], base), approach)


class Tracker:
    """Non-learning local comparator with the same contact controller and decision rate."""

    def __init__(self, base, threshold, contact=False):
        self.contact = contact
        self.base = base
        self.threshold = threshold

    def reset(self, b):
        assert b.name == "doorway"
        self.release = torch.zeros(b.n, b.k, dtype=torch.long)

    def act(self, b):
        x = b.obs
        if b.t % 10 == 0:
            p = x[..., 6] - x[..., 11]
            go = p * (p - x[..., 4]).sign() > self.threshold
            self.release[go & (self.release == 0) & ~b.stopped[:, None]] = b.t + 1
        return tracking_action(x, self.base, self.release > 0, contact=self.contact)
