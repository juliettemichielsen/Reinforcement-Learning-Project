"""Extend all trained heads without warming up from a final model with a fresh optimizer."""

import argparse
import random
import time

import torch

from experiments.handoff.demos import collect, imitation, pretrain, schedule
from experiments.handoff.learn import rollout, update
from experiments.handoff.policies import Controller
from experiments.longrun.base import (
    EXTRA,
    LEARNED,
    MARKS,
    K,
    N,
    finish,
    folder,
    resume,
    snap,
    state,
)


def run(name, arm, seed, end=200, smoke=False):
    torch.set_num_threads(1)
    random.seed(seed)
    torch.manual_seed(seed)
    path = folder(name, arm, seed)
    if not smoke:
        path.mkdir(exist_ok=True, parents=True)
    n = N[name] if not smoke else 8
    rows = schedule(name, seed, end)
    supervised = arm in ("clone", "dagger", "distill", "bc")
    timed = time.monotonic()
    # The first five batches of 'ours' were trained by the bc module in a separate process.
    model = Controller(name, "bc" if arm == "ours" else "dagger" if arm == "clone" else arm)
    if supervised:
        opts = [torch.optim.Adam(model.pi.parameters(), lr=0.002)]
    else:
        opts = [
            torch.optim.Adam(
                [*model.pi.parameters(), model.logstd], lr=0.0002 if model.high else 0.0001, eps=1e-5
            ),
            torch.optim.Adam(model.v.parameters(), lr=0.0005, eps=1e-5),
        ]
    start = resume(path, model, opts) if not smoke else {"i": 0}
    begin = start["i"]
    demo = start.get("demo")
    if arm in ("ours", "contact", "adaptive") and not begin:
        demo = pretrain(model, seed, rows[: 1 if smoke else 5], n, smoke)
        if arm == "ours" and not smoke:
            torch.manual_seed(seed)
            Controller(name, "ours")
            Controller(name, "bc")
        begin = 5
    model.arm = "dagger" if arm == "clone" else arm
    if supervised:
        store = start.get("store", [])
    del start
    print("iter success entry live fallback updates max_kl loss seconds", flush=True)
    for i in range(begin, end):
        if supervised:
            data, sr = collect(model, rows[i], n, 0 if arm == "clone" else i)
            if arm != "bc":
                data = data[torch.randperm(len(data))[:12000]]
            store.append(data)
            steps = 0 if i < 4 else (1000 if i == 4 else 100)
            if smoke and steps:
                steps = 2
            loss = torch.tensor(float("nan"))
            # Use all earlier labels. Concatenate once per round, never rebuild the
            # replay buffer inside the minibatch loop.
            if steps:
                samples = torch.cat(store)
                for j in range(steps):
                    sample = samples[torch.randint(len(samples), (512,))]
                    loss = imitation(model, sample)
                    opts[0].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.pi.parameters(), 1.0)
                    opts[0].step()
                del samples
            extra = [round(sr, 5), "-", "-", "-", steps, "-", round(loss.item(), 6)]
        else:
            data, info = rollout(model, rows[i], n)
            stats = update(model, data, *opts, demo, 2 if smoke else (8 if model.high else 4))
            extra = [*info, *stats]
        print(i + 1, *extra, round(time.monotonic() - timed, 3), flush=True)
        if smoke:
            continue
        if i + 1 in MARKS:
            snap(name, arm, seed, MARKS.index(i + 1) + 1, model.state_dict())
        if (i + 1) % 25 == 0 or i + 1 == end:
            state(path, i + 1, model, opts, demo=demo, store=store if supervised else [])
    if not smoke:
        finish(path, end)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=K)
    p.add_argument("arm", choices=LEARNED + EXTRA[:2])
    p.add_argument("seed", type=int)
    p.add_argument("--end", type=int, default=200)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.name, a.arm, a.seed, 6 if a.smoke else a.end, a.smoke)
