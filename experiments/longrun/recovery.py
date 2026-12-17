"""Local, history-conditioned recovery over the fixed contact controller. Doorway only.

The actor never receives fault labels, victim IDs, other observations or true poses.
The environment labels are used in training losses and offline detection metrics only.
"""

import argparse
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.batch import Batch
from experiments.handoff.common import missions, weights
from experiments.handoff.policies import local, mlp
from experiments.longrun.base import MARKS, N, finish, folder, resume, snap, state

OPP = "adversarial|closest|step:0|perm"
FROZEN = "frozen|closest|step:0|perm"
RANDOM = "random|closest|step:0|perm"


def schedule(seed):
    rows = missions("doorway", "train")
    choices = [r for r in rows if r["faults"] == "healthy"]
    bank = {(r["geometry"], r["noise"], r["faults"]): r for r in rows}
    rng = random.Random(28727 + seed)
    result = []
    for block in range(40):
        h = rng.choice(choices)
        seedval = 40000000 + seed * 10000 + block
        other = [FROZEN, RANDOM, "adversarial|closest|door_straddle|perm", "healthy"][block % 4]
        for f in [
            "healthy",
            OPP,
            other,
            OPP,
            rng.choice([RANDOM, FROZEN, "adversarial|closest|door_straddle|perm", "healthy"]),
        ]:
            row = bank[h["geometry"], h["noise"], f]
            result.append(dict(row, seed=seedval + (2000 if len(result) % 5 >= 3 else 0)))
    return result


class Recovery(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.recurrent = arm in ("gru", "reset")
        self.rule = Tracker(weights("baseline"), THRESHOLD, contact=True)
        self.encoder = (
            nn.GRU(20, 32)
            if self.recurrent
            else nn.Sequential(nn.Linear(20, 96), nn.Tanh(), nn.Linear(96, 32), nn.Tanh())
        )
        self.detect = nn.Linear(32, 1)
        self.policy = nn.Linear(32, 1)
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        self.v = mlp(8 * 20, 1, 96)

    def reset(self, b):
        self.rule.reset(b)
        self.h = None
        self.last = torch.zeros_like(b.obs[..., :2])
        self.release = self.rule.release
        self.gate = torch.zeros_like(self.release, dtype=torch.bool)
        self.risk = torch.zeros_like(self.release, dtype=torch.float)

    def heads(self, x, h=None):
        # Time x environments x robots x local features.
        if self.recurrent:
            y, h = self.encoder(x.flatten(1, 2), h)
            y = y.reshape(*x.shape[:-1], -1)
        else:
            y = self.encoder(x)
        anomaly = self.detect(y).squeeze(-1)
        # The policy may raise or lower the intervention threshold. Zero correction
        # defaults to requiring a detector probability of about 62%.
        gate = anomaly - 0.5 + 1.5 * self.policy(y).squeeze(-1).tanh()
        return gate, anomaly, h

    def features(self, b, u):
        f, flip = local(b.obs, "doorway")
        previous = self.last if self.recurrent and self.arm != "reset" else torch.zeros_like(self.last)
        return torch.cat(
            [
                f,
                u * flip,
                previous * flip,
                (self.release > 0)[..., None].float(),
                torch.full_like(u[..., :1], b.t / 300),
            ],
            -1,
        )

    def act(self, b, sample=False):
        u = self.rule.act(b)
        near = b.obs[..., 6:8].norm(dim=-1) < 0.26
        if self.arm == "strong":
            self.gate = torch.ones_like(near)
        elif b.t % 10 == 0:
            x = self.features(b, u)
            z, d, self.h = self.heads(x[None], None if self.arm == "reset" else self.h)
            self.risk = d[0].sigmoid()
            self.gate = (torch.rand_like(z[0]) < z[0].sigmoid()) if sample else z[0] > 0
            if b.t == 0:
                self.gate.zero_()
            self.record = (x, z[0], self.gate.float())
        self.near = near
        self.last = torch.where((self.gate & near)[..., None], (1.6 * u).clamp(-1, 1), u)
        return self.last


@torch.no_grad()
def collect(m, row, n):
    b = Batch(row, n)
    m.reset(b)
    values = []
    states = []
    logits = []
    actions = []
    masks = []
    rewards = []
    eligible = []
    labels = []
    valid = []
    distance = b.scn._crate_dist_left()
    live = 0
    for step in range(30):
        alive = ~b.stopped
        labels.append((b.scn.fault_type == 3).any(1)[:, None].expand(-1, b.k))
        valid.append(alive[:, None] & ~b.unforced & (step > 0))
        use = torch.zeros_like(b.unforced)
        total = torch.zeros(n)
        for t in range(10):
            active = ~b.stopped
            live += int(active.sum())
            u = m.act(b, True)
            if t == 0:
                x, z, g = m.record
                states.append(x)
                logits.append(z)
                actions.append(g)
                values.append(m.v(x.flatten(1)).squeeze(-1))
            b.step(u)
            use |= active[:, None] & m.near & ~b.unforced & (step > 0)
            remaining = b.scn._crate_dist_left()
            total += 0.997**t * ((distance - remaining - 0.0005) * active + b.new.float())
            distance = remaining
        rewards.append(total)
        masks.append(alive)
        eligible.append(use)
    r, v, mask = map(torch.stack, (rewards, values, masks))
    adv = torch.zeros_like(v)
    for j in reversed(range(len(r))):
        tail = 0.997**10 * mask[j + 1] * (v[j + 1] + 0.95 * adv[j + 1]) if j + 1 < len(r) else 0.0
        adv[j] = r[j] - v[j] + tail
    ret = adv + v
    use = torch.stack(eligible)
    used = adv[use.any(2)]
    adv = (adv - used.mean()) / used.std(unbiased=False).clamp_min(1e-5)
    batch = (
        torch.stack(states),
        torch.stack(logits),
        torch.stack(actions),
        use,
        mask,
        adv,
        ret,
        torch.stack(labels),
        torch.stack(valid),
    )
    return batch, [float(b.stopped.float().mean()), float((b.cross > 0).float().mean()), live]


def update(m, data, actor, critic):
    # Reconstruct the entire unbroken history for every sampled environment.
    x, old, u, eligible, mask, adv, ret, truth, valid = data
    counts = 0
    peak = 0.0
    stop = False
    for _ in range(6):
        for ix in torch.randperm(x.shape[1]).split(44):
            obs = x[:, ix]
            alive = mask[:, ix]
            vloss = F.smooth_l1_loss(m.v(obs.flatten(-2)).squeeze(-1)[alive], ret[:, ix][alive])
            critic.zero_grad()
            vloss.backward()
            nn.utils.clip_grad_norm_(m.v.parameters(), 0.5)
            critic.step()
            use = eligible[:, ix]
            if stop or not use.any():
                continue
            logits, detect, _ = m.heads(obs)
            z = logits[use]
            g = u[:, ix][use]
            prior = old[:, ix][use]
            diff = F.binary_cross_entropy_with_logits(
                prior, g, reduction="none"
            ) - F.binary_cross_entropy_with_logits(z, g, reduction="none")
            ratio = diff.exp()
            kl = float((ratio - 1 - diff).detach().mean())
            peak = max(peak, kl)
            if kl > 0.02:
                stop = True
                continue
            a = adv[:, ix, None].expand_as(use)[use]
            pg = -torch.minimum(a * ratio, a * ratio.clamp(0.8, 1.2)).mean()
            keep = valid[:, ix]
            aux = F.binary_cross_entropy_with_logits(detect[keep], truth[:, ix][keep].float())
            entropy = (F.softplus(z) - z.sigmoid() * z).mean()
            loss = pg + 0.35 * aux - 0.001 * entropy
            if not torch.isfinite(loss):
                raise RuntimeError("bad gradient")
            actor.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.param_groups[0]["params"], 0.5)
            actor.step()
            counts += 1
    return counts, peak, float(vloss.detach())


def run(arm, seed, smoke=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    m = Recovery(arm)
    params = [p for k, p in m.named_parameters() if not k.startswith("v.")]
    opts = (
        torch.optim.Adam(params, lr=0.0004, eps=1e-5),
        torch.optim.Adam(m.v.parameters(), lr=0.0005, eps=1e-5),
    )
    d = folder("doorway", arm, seed)
    begin = 0 if smoke else resume(d, m, opts)["i"]
    t = time.monotonic()
    print("iter success entry live fallback updates max_kl loss seconds", flush=True)
    for i, row in enumerate(schedule(seed)):
        if i < begin:
            continue
        data, info = collect(m, row, 12 if smoke else N["doorway"])
        metrics = update(m, data, *opts)
        print(i + 1, *info, 0, *metrics, round(time.monotonic() - t, 2), flush=True)
        if smoke:
            if i == 1:
                return
            continue
        if i + 1 in MARKS:
            snap("doorway", arm, seed, MARKS.index(i + 1) + 1, m.state_dict())
        if (i + 1) % 25 == 0:
            state(d, i + 1, m, opts)
    finish(d, 200)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["doorway"])
    p.add_argument("arm", choices=["gru", "memoryless"])
    p.add_argument("seed", type=int)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.arm, a.seed, a.smoke)
