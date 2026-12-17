"""Check how the policy ratio behaves at unchanged weights, before any updates."""

import csv

import torch

from experiments.longrun.base import ROOT
from experiments.longrun.plain import K, N, Plain, missions, rollout, train_row


@torch.no_grad()
def measure(name, seed):
    m = Plain(name)
    rows = missions(name, "train")
    import random

    row = train_row(name, seed, 0, random.Random(seed).choice(rows))
    m.preimage = True
    torch.manual_seed(1100 + seed)
    (x, raw, p, a, r), _ = rollout(m, row, N[name] // 4)
    torch.manual_seed(1100 + seed)
    m.preimage = False
    (x2, u, old, a2, r2), _ = rollout(m, row, N[name] // 4)
    assert torch.equal(x, x2) and torch.equal(a, a2) and torch.equal(r, r2)
    dist = m.dist(x)
    z = dist.base_dist.log_prob(raw)
    rec = dist.log_prob(u)
    kl = old - rec
    inz = p - z
    extreme = (u.abs() > 0.99999).any(-1)
    delta = float(kl.mean())
    print(name, seed, "KL before first update", delta, "stored", float(inz.mean()), flush=True)
    return [
        name,
        seed,
        delta,
        float(inz.mean()),
        float(extreme.float().mean()),
        float(kl[extreme].sum() / kl.numel()),
        float(kl[~extreme].sum() / kl.numel()),
        float(inz.abs().max()),
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "saturation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "env",
                "seed",
                "kl_initial",
                "preimage_kl",
                "extreme_fraction",
                "extreme_contrib",
                "remaining_contrib",
                "max_abs_preimage_diff",
            ]
        )
        for name in K:
            for seed in range(5):
                w.writerow(measure(name, seed))
