"""Teacher collection and dataset aggregation. Only train split rows are sampled."""

import argparse
import os
import random

import torch
from torch.nn import functional as F

from experiments.handoff.batch import Batch
from experiments.handoff.common import ROOT, SIZE, actor, missions, teacher
from experiments.handoff.policies import Controller, guided, local


def schedule(name, seed, rounds):
    rng = random.Random(5933 + seed)
    rows = missions(name, "train")
    healthy = [r for r in rows if r["faults"] == "healthy"]
    bykey = {(r["geometry"], r["noise"], r["faults"]): r for r in rows}
    result = []
    for index in range(0, rounds, 5):
        h = rng.choice(healthy)
        group = [h] + [
            bykey[h["geometry"], h["noise"], f + "|closest|step:0|perm"] for f in ("frozen", "random")
        ]
        group.extend(rng.choices(rows, k=2))
        for j, row in enumerate(group):
            # Reuse the same draws for healthy / frozen / random. Never reuse the test seed.
            rs = 10_000_000 + seed * 10000 + index + max(0, j - 2)
            result.append(dict(row, seed=str(rs)))
    return result[:rounds]


def save(m, seed, count, path=None):
    if path is None:
        path = ROOT / "models" / m.name / m.arm / f"s{seed}.pt"
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"weights": m.state_dict(), "seed": seed, "arm": m.arm, "env": m.name, "steps": count}, tmp
    )
    os.replace(tmp, path)


@torch.no_grad()
def collect(m, row, n, iteration, *, stats=None):
    b = Batch(row, n)
    m.reset(b)
    xs = []
    ys = []
    labels = []
    good = []
    tracking = m.name == "doorway" and m.arm in ("adaptive", "contact", "distill")
    if tracking:
        from experiments.handoff.approach import THRESHOLD, Tracker

        rule = Tracker(m.base, THRESHOLD, contact=m.arm in ("contact", "distill"))
        rule.reset(b)
    for t in range(b.steps):
        u = rule.act(b) if tracking else teacher(b, m.base)
        if m.name == "corner":
            switched = ~b.scn._before_turn()
        else:
            switched = b.cross > 0
        alive = ~b.stopped
        if m.arm in ("dagger", "distill") and iteration >= 5:
            # DAgger with a finite expert-only prefix and zero mixing thereafter.
            action = m.act(b)
        else:
            action = u
        record = (t % 2 == 0) if m.arm in ("dagger", "distill") else (t % 10 == 0)
        if record:
            xs.append(b.obs)
            ys.append(u)
            labels.append((rule.release > 0) if tracking else switched[:, None].expand(-1, b.k))
        b.step(action)
        if record:
            good.append(alive[:, None] & ~b.unforced)
    mask = torch.cat(good)
    if m.arm in ("adaptive", "contact"):
        mask &= b.stopped.repeat(len(good))[:, None]
    data = torch.cat(
        [torch.cat(xs)[mask], torch.cat(ys)[mask], torch.cat(labels)[mask][:, None].float()], -1
    )
    if stats is not None:
        live = torch.where(b.stopped, b.finish, b.steps).sum()
        stats["live"] = stats.get("live", 0) + int(live)
    return data, b.stopped.float().mean().item()


def imitation(m, data):
    x, y, g = data[:, :13], data[:, 13:15], data[:, 15]
    f, flip = local(x, m.name)
    pred = m.pi(f)
    if m.arm in ("dagger", "distill"):
        return F.mse_loss(pred.tanh(), y * flip)
    gate = F.binary_cross_entropy_with_logits(pred[:, 2], g)
    # Gradients flow through the frozen actor to the target, never into its weights.
    if m.arm in ("adaptive", "contact") and m.name == "doorway":
        from experiments.handoff.approach import tracking_action

        force = tracking_action(x, m.base, g.bool(), pred[:, :2], contact=m.arm == "contact")
    else:
        z = guided(x, m.name, pred[:, :2], g.bool())
        force = actor(z, m.base)
    return gate + 0.5 * F.mse_loss(force, y) + 0.005 * pred[:, :2].square().mean()


def pretrain(m, seed, rows, n, smoke=False, *, stats=None):
    optimizer = torch.optim.Adam(m.pi.parameters(), lr=0.002)
    store = []
    for i, row in enumerate(rows):
        data, sr = collect(m, row, n, i, stats=stats)
        if m.arm in ("dagger", "distill"):
            # Equal samples per round limit storage and retain early expert states.
            data = data[torch.randperm(len(data))[:12000]]
        store.append(data)
        if i < 4 and (i + 1) < len(rows):
            continue
        samples = torch.cat(store)
        for _ in range(8 if smoke else (1000 if i <= 4 else 100)):
            mini = samples[torch.randint(len(samples), (512,))]
            loss = imitation(m, mini)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.pi.parameters(), 1.0)
            optimizer.step()
        print(
            "imitation",
            i + 1,
            "n",
            len(samples),
            "success",
            round(sr, 3),
            "loss",
            round(loss.item(), 5),
            flush=True,
        )
    return samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SIZE)
    p.add_argument("arm", choices=["bc", "dagger", "distill"])
    p.add_argument("seed", type=int)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    m = Controller(a.name, a.arm)
    rounds = 2 if a.smoke else (5 if a.arm == "bc" else 50)
    n = 8 if a.smoke else (132 if a.name == "doorway" else 80)
    data = pretrain(m, a.seed, schedule(a.name, a.seed, rounds), n, a.smoke)
    if a.smoke:
        return
    count = n * (300 if a.name == "doorway" else 500) * rounds
    if a.arm == "bc":
        path = ROOT / "demonstrations" / a.name
        path.mkdir(parents=True, exist_ok=True)
        torch.save(data, path / f"s{a.seed}.pt")
    save(m, a.seed, count)
    print("COMPLETE", count, flush=True)


if __name__ == "__main__":
    main()
