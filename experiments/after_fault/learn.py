"""Decentralized predictors trained from same-state continuations or a fault label."""

from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from experiments.after_fault.benchmark import OUT
from experiments.after_fault.forks import CHECK, SIZES

KINDS = ("value", "snapshot", "diagnose")
SEEDS = (231, 232, 233)


@lru_cache(maxsize=1)
def archive():
    return ZipFile(OUT / "forks.zip")


def read(split, i, fault, arm):
    path = OUT / split / f"{i:02}_{fault}_{arm}.npz"
    source = path if path.is_file() else BytesIO(archive().read(str(path.relative_to(OUT))))
    with np.load(source, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def utility(data):
    finish = data["finish"]
    return (
        (finish > 0).astype(float)
        - 0.001 * np.where(finish > 0, finish, 300)
        - 0.001 * data["postwall"]
        - 0.0002 * data["postdrive"]
    )


def dataset():
    inputs, targets, labels, valid = [], [], [], []
    for i in range(SIZES["fit"]):
        for fault in ("healthy", "adversarial"):
            base = read("fit", i, fault, "near")
            other = read("fit", i, fault, "rear")
            assert base["snapshot"] == other["snapshot"]
            assert np.array_equal(base["victim"], other["victim"])
            if fault == "healthy":
                fingerprint = base["pre"]
            else:
                assert fingerprint == base["pre"]
            # Remove completed episodes and robots that cannot execute their action.
            eligible = (base["finish"] == 0) | (base["finish"] > CHECK)
            mask = (np.arange(8) != base["victim"][:, None]) & eligible[:, None]
            inputs.append(base["x"])
            valid.append(mask)
            targets.append(utility(other) - utility(base))
            labels.append(np.full(len(eligible), float(fault != "healthy")))
    x = torch.from_numpy(np.concatenate(inputs))
    keep = torch.from_numpy(np.concatenate(valid))
    y = torch.tensor(np.concatenate(targets), dtype=torch.float)
    fault = torch.tensor(np.concatenate(labels), dtype=torch.float)
    return x, keep, y, fault


def net(d):
    return nn.Sequential(
        nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1)
    )


def train(kind, seed, inputs, keep, benefit, fault):
    torch.manual_seed(seed)
    # Match each episode's total loss weight regardless of the number of healthy robots.
    d = 17 if kind == "snapshot" else inputs.size(-1)
    x = inputs[..., :d]
    mean = x[keep].mean(0)
    scale = x[keep].std(0).clamp_min(1e-4)
    x = ((x - mean) / scale).clamp(-5, 5)
    diag = kind == "diagnose"
    y = (fault if diag else benefit * 5)[:, None].expand_as(keep)
    w = keep.float() / keep.sum(1, keepdim=True).clamp_min(1)
    model = net(d)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    active = keep.any(1).nonzero().flatten()
    for _ in range(12):
        for idx in active[torch.randperm(len(active))].split(128):
            z = model(x[idx]).squeeze(-1)
            err = (
                nn.functional.binary_cross_entropy_with_logits(z, y[idx], reduction="none")
                if diag
                else (z - y[idx]).square()
            )
            loss = (w[idx] * err).sum(1).mean()
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"state": model.state_dict(), "mean": mean, "scale": scale, "seed": seed, "dim": d}


class Ensemble:
    def __init__(self, kind, states):
        self.kind = kind
        self.d = states[0]["dim"]
        self.mean, self.scale = states[0]["mean"], states[0]["scale"]
        self.nets = []
        for state in states:
            m = net(self.d)
            m.load_state_dict(state["state"])
            self.nets.append(m.eval())

    @torch.no_grad()
    def __call__(self, x):
        x = ((x[..., : self.d] - self.mean) / self.scale).clamp(-5, 5)
        logits = torch.stack([m(x).squeeze(-1) for m in self.nets])
        if self.kind == "diagnose":
            return logits.sigmoid().mean(0) - 0.5
        return logits.mean(0) / 5


def restore():
    states = torch.load(OUT / "selectors.pt", weights_only=True, map_location="cpu")
    return {k: Ensemble(k, v) for k, v in states.items()}


def main():
    torch.set_num_threads(1)
    batch = dataset()
    x, keep, y, _ = batch
    print(
        "Paired starts", len(x), "active", int(keep.any(1).sum()), "local inputs", int(keep.sum())
    )
    print("Training-only mean utility difference", float(y.mean()))
    output = {kind: [train(kind, seed, *batch) for seed in SEEDS] for kind in KINDS}
    torch.save(output, OUT / "selectors.pt")
    for k, f in restore().items():
        print(k, "training activation", float((f(x)[keep] > 0).float().mean()))


if __name__ == "__main__":
    main()
