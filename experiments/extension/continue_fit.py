"""Validated, independent 16M to 24M continuations. Never write to results/matched."""

import json
import random
import time
from pathlib import Path

import torch

from experiments.handoff.common import missions
from experiments.longrun import base, recovery
from experiments.longrun.report import records
from experiments.matched import train

OUT = Path("results/extension")
ARMS = {"doorway": ("plain", "res_contact", "residual", "mapush"), "corner": ("ours", "dagger")}
TEAMS = [(e, a, s) for e, arms in ARMS.items() for a in arms for s in range(5)]
ENDPOINTS = (80, 96)


def marks(env, last=96):
    return {round(i * 250000 / base.B[env]): i for i in range(1, last + 1)}


def folder(env, arm, seed):
    return OUT / "fits" / env / arm / f"s{seed}"


def schedule(env, seed, last=96):
    # Continue the original RNG stream, including the partial block at batch 404.
    rows = missions(env, "train")
    healthy = [r for r in rows if r["faults"] == "healthy"]
    bank = {(r["geometry"], r["noise"], r["faults"]): r for r in rows}
    rng = random.Random(7707 + seed)
    stream = []
    n = max(marks(env, last))
    for block in range(0, n, 5):
        row = rng.choice(healthy)
        start = 60000000 + 10000 * seed + block
        for fault in ("healthy", recovery.FROZEN, recovery.RANDOM, recovery.OPP):
            stream.append(dict(bank[row["geometry"], row["noise"], fault], seed=start))
        stream.append(dict(rng.choice(rows), seed=start + 1))
    prefix = train.schedule(env, seed)
    assert stream[: len(prefix)] == prefix
    return stream[:n]


def read_state(team, last=96):
    env, arm, seed = team
    src = train.folder(*team)
    dst = folder(*team)
    resume = dst if (dst / "resume.pt").exists() else src
    end = max(train.marks(env))
    meta = json.loads((src / "done.json").read_text())
    rate = json.loads((train.ROOT / "chosen" / env / f"{arm}.json").read_text())["rate"]
    expected = (env, arm, seed, end * base.B[env], rate)
    assert tuple(meta[k] for k in ("name", "arm", "seed", "steps", "rate")) == expected
    model = train.build(env, arm)
    opts = train.optimizers(model, arm, rate)
    state = base.resume(resume, model, opts)
    i = state["i"]
    assert end <= i <= max(marks(env, last)) and state["rate"] == rate
    if resume == src:
        assert i == end and state["history"] == list(records(src / "progress.jsonl"))
        ck = torch.load(src / "c64.pt", map_location="cpu", weights_only=True)
        assert (
            tuple(ck[k] for k in ("env", "arm", "seed", "steps", "rate")) == expected
            and ck["index"] == 64
        )
        assert all(torch.equal(v, ck["weights"][k]) for k, v in model.state_dict().items())
    for opt in opts:
        assert opt.state and all(
            torch.isfinite(p).all()
            for d in opt.state.values()
            for p in d.values()
            if torch.is_tensor(p)
        )
    assert state["history"][-1]["i"] == i
    if arm == "dagger":
        assert len(state["store"]) == i and sum(map(len, state["store"])) == sum(
            r["labels"] for r in state["history"]
        )
    if arm == "ours":
        assert len(state["demo"]) == state["history"][0]["labels"]
    return model, opts, state


def validate(team):
    _model, opts, s = read_state(team)
    return {
        "team": team,
        "batch": s["i"],
        "opts": len(opts),
        "labels": sum(r.get("labels", 0) for r in s["history"]),
        "rate": s["rate"],
    }


def extend(team, last=96, deadline=None):
    env, arm, seed = team
    dst = folder(*team)
    dst.mkdir(parents=True, exist_ok=True)
    model, opts, s = read_state(team, last)
    history, demo, store, rate, begin = (s[k] for k in ("history", "demo", "store", "rate", "i"))
    del s
    stream = schedule(env, seed, last)
    assert all(
        (rec["mission"], rec["start"]) == (stream[rec["i"] - 1]["id"], stream[rec["i"] - 1]["seed"])
        for rec in history
        if "mission" in rec
    )
    elapsed = history[-1]["seconds"]
    start = time.monotonic()
    checkpoints = marks(env, last)
    with (dst / "progress.jsonl").open("w") as f:
        for rec in history:
            print(json.dumps(rec, allow_nan=False), file=f)
        for i in range(begin, len(stream)):
            row = stream[i]
            info = train.step(model, row, arm, i, opts, demo, store)
            rec = {
                "i": i + 1,
                "mission": row["id"],
                "start": row["seed"],
                "seconds": round(elapsed + time.monotonic() - start, 2),
                **info,
            }
            print(json.dumps(rec, allow_nan=False), file=f, flush=True)
            history.append(rec)
            j = checkpoints.get(i + 1)
            if j is not None:
                assert all(torch.isfinite(p).all() for p in model.parameters())
                base.atomic(
                    {
                        "weights": model.state_dict(),
                        "env": env,
                        "arm": arm,
                        "seed": seed,
                        "index": j,
                        "steps": (i + 1) * base.B[env],
                        "rate": rate,
                    },
                    dst / f"c{j:02}.pt",
                )
            pause = deadline is not None and time.monotonic() >= deadline
            if (i + 1) % 25 == 0 or j in ENDPOINTS or (last > 96 and j is not None) or pause:
                base.state(
                    dst, i + 1, model, opts, demo=demo, store=store, history=history, rate=rate
                )
            if pause and i + 1 < len(stream):
                return None
    train.write(dst / "done.json", {"team": team, "rate": rate, "steps": len(stream) * base.B[env]})
    return team


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(5) as pool:
        checked = list(pool.map(validate, TEAMS))
    train.write(OUT / "preflight.json", checked)
    print("Validated", len(checked), "training states")
