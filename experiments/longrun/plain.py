"""Dense CPU MAPPO for the database protocol. No policies or rewards are shared with the handoff agent."""

import argparse
import json
import random
import time

import torch
from tensordict.nn import NormalParamExtractor
from torch import nn
from torch.nn import functional as F
from torchrl.modules import TanhNormal

from experiments.database.fast import Collector
from experiments.handoff.common import missions, weights
from experiments.handoff.policies import mlp
from experiments.longrun.base import K, N, finish, folder, resume, snap, state


def train_row(name, seed, round_index, row):
    return dict(row, seed=1000 + seed * 100000 + round_index + 1)


class Plain(nn.Module):
    def __init__(self, name, hidden=256):
        super().__init__()
        self.name = name
        self.preimage = False
        self.pi = mlp(13, 4, 256)
        self.head = NormalParamExtractor()
        self.v = mlp(13 * K[name], 1, hidden)
        with torch.no_grad():
            for layer, (weight, bias) in zip(self.pi[::2], weights("baseline"), strict=True):
                layer.weight.zero_()
                layer.weight[:, : weight.shape[1]].copy_(weight)
                layer.bias.copy_(bias)

    def dist(self, x):
        mu, sd = self.head(self.pi(x))
        return TanhNormal(mu, sd)

    def reset(self, b):
        pass

    def act(self, b):
        return self.pi(b.obs)[..., :2].tanh()


def gae(r, v, done):
    adv = torch.zeros_like(r)
    tail = 0.0
    for t in range(len(r) - 1, -1, -1):
        nxt = 0.99 * (~done[t])[:, None] * (v[t + 1] + 0.9 * tail) if t + 1 < len(r) else 0.0
        tail = r[t] - v[t] + nxt
        adv[t] = tail
    return adv


@torch.no_grad()
def rollout(m, row, n, steps=None):
    b = Collector(row, n)
    if steps:
        b.steps = steps
    xs = []
    us = []
    ps = []
    rs = []
    ends = []
    faults = []
    for _ in range(b.steps):
        x = b.obs
        dist = m.dist(x)
        if m.preimage:
            draw = dist.base_dist.rsample()
            u = dist.transforms[0](draw)
            score = dist.base_dist.log_prob(draw)
        else:
            u, score = dist.rsample_and_log_prob()
            draw = u
        xs.append(x)
        us.append(draw)
        ps.append(score)
        faults.append(b.scn.faulty.clone())
        reward, goal = b.transition(u)
        rs.append(reward)
        ends.append(goal)
    xs, us, ps, r, done, faults = map(torch.stack, (xs, us, ps, rs, ends, faults))
    successes = int(done.sum())
    complete = successes + n - int(done[-1].sum())
    done[-1] = True
    v = m.v(xs.flatten(-2))
    a = gae(0.1 * r, v, done)
    ret = a + v
    healthy = a[~faults]
    a = ((a - healthy.mean()) / (healthy.std() + 1e-8)).masked_fill(faults, 0.0)
    data = tuple(z.flatten(0, 1) for z in (xs, us, ps, a, ret))
    return data, successes / complete


def loss(m, x, u, p, a, ret):
    d = m.dist(x)
    diff = (d.base_dist.log_prob(u) if m.preimage else d.log_prob(u)) - p
    ratio = diff.exp()
    objective = -torch.minimum(a * ratio, a * ratio.clamp(0.8, 1.2)).mean()
    entropy = -d.rsample_and_log_prob((1,))[1].mean()
    value = F.smooth_l1_loss(m.v(x.flatten(-2)).expand_as(ret), ret)
    return objective - 0.003 * entropy + value, -diff.detach().mean()


def optimize(m, data, opt, epochs=20, mb=1000):
    peak = 0.0
    count = 0
    kl_total = 0.0
    for _ in range(epochs):
        for ix in torch.randperm(len(data[0])).split(mb):
            if ix.numel() < mb:
                continue
            z, kl = loss(m, *(q[ix] for q in data))
            peak = max(peak, float(kl))
            if not torch.isfinite(z):
                raise RuntimeError("non-finite PPO loss")
            if kl > 0.03:
                return count, peak, kl_total / max(1, count)
            opt.zero_grad()
            z.backward()
            nn.utils.clip_grad_norm_(m.pi.parameters(), 1.0)
            nn.utils.clip_grad_norm_(m.v.parameters(), 1.0)
            opt.step()
            count += 1
            kl_total += float(kl)
    return count, peak, kl_total / max(1, count)


def run(name, arm, seed, end, smoke=False):
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)
    path = folder(name, arm, seed)
    if not smoke:
        path.mkdir(parents=True, exist_ok=True)
    m = Plain(name)
    m.preimage = arm == "plain_z"
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    begin = 0 if smoke else resume(path, m, [opt])["i"]
    rows = missions(name, "train")
    rng = random.Random(seed)
    t0 = time.monotonic()
    epochs = {"plain": 20, "plain4": 4, "plain8": 8, "plain_z": 4}[arm]
    for i in range(end):
        row = rng.choice(rows)
        if i < begin:
            continue
        q = train_row(name, seed, i, row)
        t1 = time.monotonic()
        data, sr = rollout(m, q, N[name] // 4, 40 if smoke else None)
        t2 = time.monotonic()
        updates, peak, mean = optimize(
            m, data, opt, epochs if not smoke else 1, mb=256 if smoke else 1000
        )
        t3 = time.monotonic()
        print(
            json.dumps(
                {
                    "i": i + 1,
                    "sr": sr,
                    "rollout": t2 - t1,
                    "update": t3 - t2,
                    "elapsed": t3 - t0,
                    "count": updates,
                    "peak": peak,
                    "kl": mean,
                    "mission": q["id"],
                    "start": q["seed"],
                }
            ),
            flush=True,
        )
        if smoke:
            continue
        if (i + 1) % 25 == 0:
            snap(name, arm, seed, (i + 1) // 25, m.state_dict())
        if (i + 1) % 50 == 0 or i + 1 == end:
            state(path, i + 1, m, [opt])
    if end == 800 and not smoke:
        finish(path, 200)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=K)
    p.add_argument("arm", choices=["plain", "plain4", "plain8", "plain_z"])
    p.add_argument("seed", type=int)
    p.add_argument("--end", default=800, type=int)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.name, a.arm, a.seed, 1 if a.smoke else a.end, a.smoke)
