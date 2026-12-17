"""Restartable scoring of locked development panel and full 100-episode endpoints."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import torch

from experiments.handoff.batch import Batch
from experiments.handoff.common import missions
from experiments.handoff.policies import Controller
from experiments.longrun.base import EXTRA, LEARNED, ROOT, K, folder
from experiments.longrun.recovery import FROZEN, OPP, RANDOM, Recovery

PLAIN = ("plain", "plain4", "plain_z")
MEM = ("gru", "memoryless", "reset")
PROBES = (50, 100, 150)
CHUNK = 16


def teams():
    for name in K:
        for arm in PLAIN + LEARNED + (EXTRA if name == "doorway" else ()):
            for seed in range(5):
                yield name, arm, seed


def panel(name):
    filters = {
        "doorway": ("door_w0.90_y0.30_m2_r8", "door_w0.45_y0.30_m1_r8"),
        "corner": ("corner_w0.50_e0.50_l0.30_m2_r4", "corner_w0.70_e0.70_l0.50_m1_r4"),
    }[name]
    rows = [
        r
        for r in missions(name, "dev")
        if r["faults"] in ("healthy", FROZEN, RANDOM, OPP)
        and any(r["id"].startswith(k) and n in r["id"] for k, n in zip(filters, ("a0.00", "a0.10")))
    ]
    assert len(rows) == 8
    return rows


def checkpoint(name, arm, seed, j):
    if arm == "strong":
        return Path("runs/baseline/policy.pt")
    return folder(name, "gru" if arm == "reset" else arm, seed) / f"c{j:02d}.pt"


@lru_cache(maxsize=3)
def load(name, arm, seed, j):
    path = checkpoint(name, arm, seed, j)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if arm == "strong":
        return Recovery(arm).eval(), sha
    if arm in MEM:
        model = Recovery(arm)
    elif arm in PLAIN:
        from experiments.longrun.plain import Plain

        model = Plain(name)
    else:
        model = Controller(name, "dagger" if arm == "clone" else arm)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert (state["env"], state["arm"], state["seed"], state["index"]) == (
        name,
        "gru" if arm == "reset" else arm,
        seed,
        j,
    )
    model.load_state_dict(state["weights"])
    return model.eval(), sha


@torch.no_grad()
def episode(row, arm, seed, j, count, *, loaded=None):
    m, sha = load(row["env"], arm, seed, j) if loaded is None else loaded
    b = Batch(row, count)
    m.reset(b)
    probes = {}
    measure = arm in MEM and row["split"] == "test" and row["faults"] in (OPP, "healthy")
    for t in range(b.steps):
        action = m.act(b)
        if measure and t in PROBES:
            probes[t] = [m.risk.tolist(), m.gate.int().tolist(), m.near.int().tolist()]
        b.step(action)
        if b.stopped.all():
            break
    record = {
        "id": row["id"],
        "arm": arm,
        "seed": seed,
        "split": row["split"],
        "index": j,
        "episodes": count,
        "initial": b.hash,
        "model": sha,
        "delivered": int(b.stopped.sum()),
        "crossed": int((b.cross > 0).sum()),
    }
    if row["split"] != "dev":
        trig = b.scn.trigger_step.clone()
        trig[(b.finish[:, None] > 0) & (trig >= b.finish[:, None])] = -1
        record.update(
            finish=b.finish.tolist(),
            cross=b.cross.tolist(),
            triggers=trig.T.tolist(),
            victim=b.scn.fault_robot.T.tolist(),
        )
        if measure:
            record["probes"] = probes
    return record


def shard(job):
    path, _name, arm, seed, j, rows, count = job
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as out:
        for row in rows:
            rec = episode(row, arm, seed, j, count)
            print(json.dumps(rec, separators=(",", ":"), allow_nan=False), file=out)
    os.replace(tmp, path)
    return len(rows)


def plan():
    small = {n: panel(n) for n in K}
    big = {n: missions(n, ["test", "heldout"]) for n in K}
    for n in K:
        assert len(big[n]) == {"doorway": 576, "corner": 768}[n]
    for name, arm, seed in [
        *teams(),
        ("doorway", "strong", -1),
        *(("doorway", "reset", s) for s in range(5)),
    ]:
        key = Path(name) / arm / f"s{seed}"
        if arm not in ("reset", "strong"):
            for j in range(1, 33):
                yield ROOT / "dev" / key / f"c{j:02d}.jsonl", name, arm, seed, j, small[name], 32
        for offset in range(0, len(big[name]), CHUNK):
            yield (
                ROOT / "scores" / key / f"p{offset:03d}.jsonl",
                name,
                arm,
                seed,
                32,
                big[name][offset : offset + CHUNK],
                100,
            )


def init():
    torch.set_num_threads(1)


def spare(limit):
    proc = Path("/proc")
    if not proc.is_dir():
        return limit
    busy = 0
    for file in proc.glob("[0-9]*/cmdline"):
        try:
            args = file.read_bytes().split(b"\x00")
        except OSError:
            continue
        busy += any(b"experiments.longrun." + n in args for n in (b"plain", b"train", b"recovery"))
    return max(2, limit - busy)


def run(limit=32):
    todo = [item for item in plan() if not item[0].is_file()]
    start = time.monotonic()
    report = -100
    pending = set()
    done = 0
    with ProcessPoolExecutor(
        max_workers=limit, mp_context=get_context("spawn"), initializer=init
    ) as pool:
        while todo or pending:
            elapsed = time.monotonic() - start
            if elapsed - report >= 60:
                cap = spare(limit)
                report = elapsed
                print(
                    round(elapsed),
                    "s",
                    done,
                    "rows done",
                    len(todo),
                    "shards left",
                    len(pending),
                    "active, cap",
                    cap,
                    flush=True,
                )
            if len(pending) < cap and todo:
                ready = []
                for i, item in enumerate(todo):
                    if checkpoint(*item[1:5]).is_file():
                        ready.append(i)
                        if len(ready) >= cap - len(pending):
                            break
                for i in reversed(ready):
                    pending.add(pool.submit(shard, todo.pop(i)))
            if pending:
                completed, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for f in completed:
                    done += f.result()
            elif todo:
                time.sleep(20)
    print("COMPLETE", done, "new rows", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=32)
    run(p.parse_args().workers)
