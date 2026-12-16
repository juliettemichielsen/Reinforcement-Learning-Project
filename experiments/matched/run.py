"""Resume the fresh fits and score completed teams with a shared CPU worker limit."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from multiprocessing import get_context

import torch

from experiments.handoff.common import missions
from experiments.longrun import score
from experiments.matched.train import ARMS, CLONES, ROOT, build, fit, folder, marks

ENDPOINTS = (48, 64)


def teams():
    for arm in (
        "plain",
        "res_contact",
        "residual",
        "mapush",
        "distill",
        "dagger",
        "ours",
        "gru",
        *CLONES,
    ):
        for name, arms in ARMS.items():
            if CLONES.get(arm, arm) in arms:
                for seed in range(5):
                    yield name, arm, seed


@lru_cache(maxsize=4)
def load(name, arm, seed, j):
    path = folder(name, arm, seed) / f"c{j:02}.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert (data["env"], data["arm"], data["seed"], data["index"]) == (name, arm, seed, j)
    model = build(name, arm)
    model.load_state_dict(data["weights"])
    return model.eval(), hashlib.sha256(path.read_bytes()).hexdigest()


def shards(name, arm, seed):
    if arm not in CLONES:
        small = score.panel(name)
        for j in marks(name).values():
            file = ROOT / "dev" / name / arm / f"s{seed}" / f"c{j:02}.jsonl"
            yield file, name, arm, seed, j, small, 32
    big = missions(name, ["test", "heldout"])
    assert len(big) == {"doorway": 576, "corner": 768}[name]
    for j in (64,) if arm in CLONES else ENDPOINTS:
        for offset in range(0, len(big), score.CHUNK):
            file = ROOT / "scores" / name / arm / f"s{seed}" / f"c{j:02}" / f"p{offset:03}.jsonl"
            yield file, name, arm, seed, j, big[offset : offset + score.CHUNK], 100


def evaluate(job):
    file, name, arm, seed, j, rows, n = job
    model = load(name, arm, seed, j)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            record = score.episode(row, arm, seed, j, n, loaded=model)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)
    os.replace(tmp, file)
    return len(rows)


def run(workers):
    start = time.monotonic()
    last = -100
    todo = list(teams())
    for name, arms in ARMS.items():
        for arm in arms:
            assert (ROOT / "chosen" / name / f"{arm}.json").exists()
    pending = {}
    ready = []
    nfit = 0
    nscore = 0
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork"), initializer=score.init
    ) as pool:
        while todo or pending or ready:
            while todo and len(pending) < workers:
                team = todo.pop(0)
                if (folder(*team) / "done.json").exists():
                    ready.extend(job for job in shards(*team) if not job[0].exists())
                    nfit += 1
                else:
                    pending[pool.submit(fit, *team)] = team
            while ready and len(pending) < workers:
                pending[pool.submit(evaluate, ready.pop())] = None
            if time.monotonic() - last >= 60:
                last = time.monotonic()
                print(
                    round(last - start),
                    "seconds",
                    nfit,
                    "fits done",
                    len(todo),
                    "waiting",
                    nscore,
                    "rows scored",
                    flush=True,
                )
            if not pending:
                continue
            done, _ = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
            for future in done:
                team = pending.pop(future)
                result = future.result()
                if team is not None:
                    nfit += 1
                    print(round(time.monotonic() - start), "trained", *team, flush=True)
                    ready.extend(job for job in shards(*team) if not job[0].exists())
                else:
                    nscore += result
    assert nfit == len(list(teams()))
    assert all(job[0].is_file() for team in teams() for job in shards(*team))
    print("COMPLETE", nfit, nscore, round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    run(parser.parse_args().workers)
