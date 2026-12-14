"""Common mission stream, independent development search and fresh endpoint fits."""

import json
import os
import random
import time
from pathlib import Path

import torch

from experiments.handoff import demos, learn
from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.common import missions
from experiments.handoff.planner import Reference
from experiments.handoff.policies import Controller, local
from experiments.longrun import base, plain, recovery, score

ROOT = Path("results/matched")
ARMS = {
    "doorway": ("plain", "mapush", "residual", "gru", "dagger", "res_contact", "distill"),
    "corner": ("plain", "mapush", "residual", "ours", "dagger"),
}
RATES = (1.0, 0.5, 2.0)
TUNE = (100, 101)
IMITATE = ("dagger", "distill")
CLONES = {"clone": "dagger", "clone_contact": "distill"}
LR = {
    "plain": 1e-4,
    "mapush": 1e-4,
    "residual": 1e-4,
    "res_contact": 1e-4,
    "gru": 4e-4,
    "ours": 2e-4,
    "dagger": 2e-3,
    "distill": 2e-3,
}


def marks(name):
    return {round(i * 250000 / base.B[name]): i for i in range(1, 65)}


def schedule(name, seed):
    rng = random.Random(7707 + seed)
    rows = missions(name, "train")
    healthy = [r for r in rows if r["faults"] == "healthy"]
    bank = {(r["geometry"], r["noise"], r["faults"]): r for r in rows}
    result = []
    for block in range(0, max(marks(name)), 5):
        h = rng.choice(healthy)
        start = 60000000 + 10000 * seed + block
        for f in ("healthy", recovery.FROZEN, recovery.RANDOM, recovery.OPP):
            result.append(dict(bank[h["geometry"], h["noise"], f], seed=start))
        result.append(dict(rng.choice(rows), seed=start + 1))
    return result[: max(marks(name))]


def selection(name):
    excluded = {r["id"] for r in score.panel(name)}
    rows = [r for r in missions(name, "dev") if r["id"] not in excluded]
    rng = random.Random(779)
    panel = []
    for fault in ("healthy", recovery.FROZEN, recovery.RANDOM, recovery.OPP):
        for noise in ("a0.00", "a0.10"):
            panel.extend(rng.sample([r for r in rows if r["faults"] == fault and noise in r["id"]], 3))
    return panel


class SweptMAPush(Controller):
    def reset(self, b):
        self.release = None
        self.path = Reference(b, swept=True)


class ContactResidual(Controller):
    """One intervention relative to the previous residual experiment, a stronger prior."""

    def __init__(self):
        super().__init__("doorway", "residual")
        self.rule = Tracker(self.base, THRESHOLD, contact=True)

    def reset(self, b):
        super().reset(b)
        self.rule.reset(b)

    def drive(self, b):
        delta = 0.5 * self.command.tanh() * local(b.obs, self.name)[1]
        return (self.rule.act(b) + delta).clamp(-1, 1)


def guidance(m, b):
    # MAPush upper controller terms. Centre positive dense terms to avoid paying
    # for staying alive once the crate could have been delivered. Scale to our horizon.
    subgoal = m.ref + 0.25 * m.command[:, 0].tanh()
    gap = (b.pkg.state.pos - b.pkg.goal.state.pos).norm(dim=-1)
    track = (subgoal - m.ref).norm(dim=-1)
    nearest = (b.wall - subgoal[:, None]).square().sum(-1).amin(-1).sqrt()
    return (0.3 * (1 / (1 + gap) - 1) + 0.5 * (1 / (1 + track) - 1) - 0.1 / (1 + nearest)) / b.steps


def build(name, arm):
    arm = CLONES.get(arm, arm)
    if arm not in ARMS[name]:
        raise ValueError((name, arm))
    if arm == "plain":
        model = plain.Plain(name)
        model.preimage = True
        return model
    if arm == "gru":
        return recovery.Recovery(arm)
    if arm == "mapush":
        return SweptMAPush(name, arm)
    if arm == "res_contact":
        return ContactResidual()
    return Controller(name, arm)


def optimizers(model, arm, rate):
    arm = CLONES.get(arm, arm)
    lr = LR[arm] * rate
    if arm == "plain":
        return [
            torch.optim.Adam(
                [
                    {"params": model.pi.parameters(), "lr": lr},
                    {"params": model.v.parameters(), "lr": LR[arm]},
                ]
            )
        ]
    if arm in IMITATE:
        return [torch.optim.Adam(model.pi.parameters(), lr=lr)]
    actor = (
        [p for k, p in model.named_parameters() if not k.startswith("v.")]
        if arm == "gru"
        else [*model.pi.parameters(), model.logstd]
    )
    return [
        torch.optim.Adam(actor, lr=lr, eps=1e-5),
        torch.optim.Adam(model.v.parameters(), lr=5e-4, eps=1e-5),
    ]


def imitation_step(model, row, n, i, opt, store, *, expert_only):
    stats = {}
    data, success = demos.collect(model, row, n, 0 if expert_only else i, stats=stats)
    store.append(data[torch.randperm(len(data))[:12000]])
    steps = 0 if i < 4 else 1000 if i == 4 else 100
    loss = None
    if steps:
        samples = torch.cat(store)
        for _ in range(steps):
            loss = demos.imitation(model, samples[torch.randint(len(samples), (512,))])
            if not torch.isfinite(loss):
                raise RuntimeError("invalid imitation loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.pi.parameters(), 1.0)
            opt.step()
    return {
        **stats,
        "success": success,
        "labels": len(store[-1]),
        "updates": steps,
        "loss": float(loss.detach()) if steps else None,
    }


def step(model, row, arm, i, opts, demo, store):
    n = base.N[row["env"]]
    if arm == "plain":
        total, sr, peaks, zero = 0, 0, [], 0
        for part in range(4):
            q = dict(row, seed=int(row["seed"]) + 1000 * part)
            data, success = plain.rollout(model, q, n // 4)
            count, peak, _ = plain.optimize(model, data, opts[0], epochs=4)
            total += count
            zero += int(count == 0)
            sr += success / 4
            peaks.append(peak)
        return {
            "success": sr,
            "live": base.B[row["env"]],
            "updates": total,
            "peak": max(peaks),
            "zero": zero,
        }
    if arm in IMITATE or arm in CLONES:
        return imitation_step(model, row, n, i, opts[0], store, expert_only=arm in CLONES)
    if arm == "gru":
        data, info = recovery.collect(model, row, n)
        count, kl, loss = recovery.update(model, data, *opts)
        info.append(0)
    else:
        data, info = learn.rollout(model, row, n, shaping=guidance if arm == "mapush" else None)
        count, kl, loss = learn.update(model, data, *opts, demo, 8 if model.high else 4)
    return {
        "success": info[0],
        "entry": info[1],
        "live": info[2],
        "fallback": info[3],
        "updates": count,
        "peak": kl,
        "loss": loss,
    }


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    os.replace(tmp, path)


def folder(name, arm, seed, trial=None):
    loc = ROOT / "train" if trial is None else ROOT / "tune" / f"v{trial}"
    return loc / name / arm / f"s{seed}"


def fit(name, arm, seed, trial=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    path = folder(name, arm, seed, trial)
    if (path / "done.json").exists():
        return
    path.mkdir(parents=True, exist_ok=True)
    rate = (
        RATES[trial]
        if trial is not None
        else json.loads((ROOT / "chosen" / name / f"{CLONES.get(arm, arm)}.json").read_text())["rate"]
    )
    model = build(name, arm)
    opts = optimizers(model, arm, rate)
    previous = base.resume(path, model, opts)
    begin = previous["i"]
    demo, store = previous.get("demo"), previous.get("store", [])
    history = previous.get("history", [])
    assert previous.get("rate", rate) == rate
    del previous
    t0 = time.monotonic()
    rows = schedule(name, seed)
    checkpoints = marks(name)
    end = 25 if trial is not None else max(checkpoints)
    if arm == "ours" and begin == 0:
        stats = {}
        demo = demos.pretrain(model, seed, rows[:5], base.N[name], stats=stats)
        begin = 5
        history.append({"i": 5, "updates": 1000, "labels": len(demo), "demos": 5, **stats})
    log = path / "progress.jsonl"
    with log.open("w") as stream:
        for row in history:
            print(json.dumps(row), file=stream)
        for i in range(begin, end):
            row = rows[i]
            result = step(model, row, arm, i, opts, demo, store)
            info = dict(
                i=i + 1,
                mission=row["id"],
                start=row["seed"],
                seconds=round(time.monotonic() - t0, 2),
                **result,
            )
            print(json.dumps(info, allow_nan=False), file=stream, flush=True)
            history.append(info)
            if trial is None and i + 1 in checkpoints:
                j = checkpoints[i + 1]
                base.atomic(
                    {
                        "weights": model.state_dict(),
                        "env": name,
                        "arm": arm,
                        "seed": seed,
                        "index": j,
                        "steps": (i + 1) * base.B[name],
                        "rate": rate,
                    },
                    path / f"c{j:02}.pt",
                )
            if trial is None and ((i + 1) % 25 == 0 or i + 1 == end):
                base.state(path, i + 1, model, opts, demo=demo, store=store, history=history, rate=rate)
    record = {
        "name": name,
        "arm": arm,
        "seed": seed,
        "trial": trial,
        "rate": rate,
        "steps": end * base.B[name],
    }
    if trial is not None:
        record["dev"] = [
            score.episode(r, arm, seed, 0, 32, loaded=(model.eval(), "tuning")) for r in selection(name)
        ]
        record["total"] = sum(r["delivered"] for r in record["dev"])
    write(path / "done.json", record)


def choose(name, arm):
    totals = []
    for v in range(len(RATES)):
        scores = []
        for s in TUNE:
            record = json.loads((folder(name, arm, s, v) / "done.json").read_text())
            assert [r["id"] for r in record["dev"]] == [r["id"] for r in selection(name)]
            assert record["steps"] == 25 * base.B[name]
            scores.append(record["total"])
        totals.append(scores)
    pick = max(range(len(RATES)), key=lambda i: sum(totals[i]))
    write(
        ROOT / "chosen" / name / f"{arm}.json",
        {"rate": RATES[pick], "totals": totals, "denominator": len(selection(name)) * 32},
    )
