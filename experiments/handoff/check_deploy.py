"""Replay observed robot inputs separately and in batches with the saved policies."""

import torch

from experiments.handoff.batch import Batch
from experiments.handoff.common import missions
from experiments.handoff.deploy import LocalPolicy
from experiments.handoff.evaluate import load


@torch.no_grad()
def check(name, arm, seed):
    row = next(
        r
        for r in missions(name, "dev")
        if "frozen|closest|step:0" in r["faults"] and "a0.10" in r["id"]
    )
    b = Batch(row, 4)
    m = load(name, arm, seed)[0]
    m.reset(b)
    worker = LocalPolicy(name, arm, seed)
    delta = 0.0
    for _ in range(b.steps):
        obs = b.obs[0, 0]
        u = m.act(b)
        local = worker(obs)
        delta = max(delta, float((u[0, 0] - local).abs().max()))
        if delta > 1e-5:
            raise AssertionError((name, arm, seed, b.t, delta))
        b.step(u)
        if b.stopped[0]:
            break
    worker.reset()
    assert worker.state.t == 0
    print(name, arm, seed, b.t, "steps", "max action error", delta, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in ["corner", "doorway"]:
        for arm in ["ours", "adaptive"] + (["contact", "distill", "near"] if name == "doorway" else []):
            for seed in range(5) if arm != "near" else [-1]:
                check(name, arm, seed)
