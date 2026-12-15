"""On-policy training for target selection, centralized subgoals and force residuals."""

import argparse
import math
import time

import torch
from torch.nn import functional as F

from experiments.handoff.batch import Batch
from experiments.handoff.common import ROOT, SIZE
from experiments.handoff.demos import imitation, pretrain, save, schedule
from experiments.handoff.policies import Controller, local, restore


def likelihood(m, out, u):
    log_std = m.logstd.clamp(-3.0, -0.5)
    # The same tanh change of variables cancels in old/new probability ratios.
    lp = (
        -0.5 * ((u[..., :2] - out[..., :2]) / log_std.exp()).square()
        - log_std
        - 0.5 * math.log(2 * math.pi)
    ).sum(-1)
    ent = (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum()
    if m.high:
        z = out[..., 2]
        g = u[..., 2]
        lp = lp * (1 - g) - F.binary_cross_entropy_with_logits(z, g, reduction="none")
        ent = ent * (1 - z.sigmoid()) + F.softplus(z) - z * z.sigmoid()
    return lp, ent


@torch.no_grad()
def rollout(m, row, n, *, shaping=None, observe=None):
    b = Batch(row, n)
    m.reset(b)
    xs = []
    actions = []
    probs = []
    eligible = []
    states = []
    values = []
    rewards = []
    masks = []
    frames = 0
    gamma = 0.997
    dist = b.scn._crate_dist_left()
    for _ in range(b.steps // m.stride):
        alive = ~b.stopped
        masks.append(alive)
        active = (m.release == 0) if m.high else torch.ones((n, b.k), dtype=torch.bool)
        x, out, u = m.decide(b, True)
        f = local(b.obs, b.name)[0] if m.central else x
        state = torch.cat([f.flatten(1), active.float(), torch.full((n, 1), b.t / b.steps)], 1)
        values.append(m.v(state).squeeze(-1))
        states.append(state)
        xs.append(x)
        actions.append(u)
        probs.append(likelihood(m, out, u)[0])
        reward = torch.zeros(n)
        usable = torch.zeros(n, b.k, dtype=torch.bool)
        for j in range(m.stride):
            live = ~b.stopped
            frames += int(live.sum())
            if observe is not None:
                record = observe(b)
            b.step(m.drive(b))
            if observe is not None and record is not None:
                record(live[:, None] & ~b.unforced)
            usable |= live[:, None] & ~b.unforced
            left = b.scn._crate_dist_left()
            reward += gamma**j * ((dist - left - 0.0005) * live + b.new.float())
            if shaping is not None:
                reward += gamma**j * live * shaping(m, b)
            dist = left
        rewards.append(reward)
        eligible.append(alive[:, None] if m.central else active & usable)
    masks = torch.stack(masks)
    values = torch.stack(values)
    r = torch.stack(rewards)
    gae = torch.zeros_like(r)
    discount = gamma**m.stride
    for i in reversed(range(len(r))):
        nxt = 0 if i == len(r) - 1 else discount * masks[i + 1] * (values[i + 1] + 0.95 * gae[i + 1])
        gae[i] = r[i] - values[i] + nxt
    x, u, old, mask, s, a, ret = [
        q[masks]
        for q in (
            torch.stack(xs),
            torch.stack(actions),
            torch.stack(probs),
            torch.stack(eligible),
            torch.stack(states),
            gae,
            gae + values,
        )
    ]
    use = mask.any(1)
    adv = (a - a[use].mean()) / a[use].std(unbiased=False).clamp_min(1e-5)
    return (x, u, old, mask, s, adv, ret), [
        round(float(b.stopped.float().mean()), 4),
        round(float((b.cross > 0).float().mean()), 4),
        frames,
        getattr(getattr(m, "path", None), "fallback", 0),
    ]


def update(m, data, opt_pi, opt_v, demo, epochs):
    x, u, old, mask, s, adv, ret = data
    count = 0
    stop = False
    peak = 0.0
    params = [*m.pi.parameters(), m.logstd]
    for epoch in range(epochs):
        for ix in torch.randperm(len(s)).split(1024):
            err = F.smooth_l1_loss(m.v(s[ix]).squeeze(-1), ret[ix])
            opt_v.zero_grad()
            err.backward()
            torch.nn.utils.clip_grad_norm_(m.v.parameters(), 0.5)
            opt_v.step()
            if stop or not mask[ix].any():
                continue
            use = mask[ix]
            out = m.pi(x[ix][use])
            logp, ent = likelihood(m, out, u[ix][use])
            diff = logp - old[ix][use]
            ratio = diff.exp()
            kl = float(((ratio - 1) - diff).mean().detach())
            peak = max(peak, kl)
            if kl > 0.02:
                stop = True
                continue
            a = adv[ix, None].expand_as(use)[use]
            loss = -torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a).mean() - 0.001 * ent.mean()
            if demo is not None:
                loss = loss + 0.03 * imitation(m, demo[torch.randint(len(demo), (512,))])
            if not torch.isfinite(loss):
                raise RuntimeError("invalid actor loss")
            opt_pi.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt_pi.step()
            count += 1
    return [count, round(peak, 6), round(err.item(), 6)]


def train(name, arm, seed, smoke=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    n = 8 if smoke else (132 if name == "doorway" else 80)
    rows = schedule(name, seed, 50)
    start = time.monotonic()
    demo = None
    m = Controller(name, arm)
    begin = 0
    if arm == "ours":
        begin = 5
        if smoke:
            demo = pretrain(m, seed, rows[:1], n, True)
        else:
            m = restore(ROOT / "models" / name / "bc" / f"s{seed}.pt", name, "bc").train()
            m.arm = arm
            demo = torch.load(ROOT / "demonstrations" / name / f"s{seed}.pt", weights_only=True)
    if arm in ("adaptive", "contact"):
        begin = 5
        demo = pretrain(m, seed, rows[: 1 if smoke else 5], n, smoke)
        if not smoke:
            m.arm = "filtered" if arm == "adaptive" else "contact_bc"
            save(m, seed, n * (300 if name == "doorway" else 500) * 5)
            m.arm = arm
    opt_pi = torch.optim.Adam([*m.pi.parameters(), m.logstd], lr=0.0002 if m.high else 0.0001, eps=1e-5)
    opt_v = torch.optim.Adam(m.v.parameters(), lr=0.0005, eps=1e-5)
    print(
        "round success crossing active_steps planner_fallback actor_updates max_kl value_loss elapsed"
    )
    for i in range(begin, begin + 1 if smoke else 50):
        data, info = rollout(m, rows[i], n)
        stats = update(m, data, opt_pi, opt_v, demo, 2 if smoke else (8 if m.high else 4))
        print(i + 1, *info, *stats, round(time.monotonic() - start, 2), flush=True)
    if not smoke:
        budget = n * (300 if name == "doorway" else 500) * 50
        save(m, seed, budget)
        print("COMPLETE", budget, flush=True)
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SIZE)
    p.add_argument("arm", choices=["ours", "residual", "mapush", "reinforce", "adaptive", "contact"])
    p.add_argument("seed", type=int)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    train(a.name, a.arm, a.seed, a.smoke)
