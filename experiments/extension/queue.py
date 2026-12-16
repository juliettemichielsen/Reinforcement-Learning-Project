"""Bounded CPU queue for transfer, continuation and checkpoint evaluation."""

import argparse
import json
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import cache, lru_cache
from multiprocessing import get_context
from pathlib import Path

import torch

from experiments.database.train import MANIFEST
from experiments.extension.continue_fit import ENDPOINTS, OUT, TEAMS, extend, folder
from experiments.handoff.common import teacher, weights
from experiments.longrun import base, recovery, score
from experiments.longrun.report import digest
from experiments.matched import run, train
from transport.database import make_row, parse_faults, read_manifest

TRANSFER = ("ours", "dagger", "clone", "plain", "teacher")
SIZES = (4, 8)
SEEDS = range(5)


def fresh(size):
    for i in range(24):
        width, length = ((0.5, 0.30), (0.7, 0.30), (0.9, 0.30), (0.7, 0.50))[i % 4]
        geom = {
            "width": width,
            "exit_width": width,
            "crate_length": length,
            "mirror": (i // 4 + i % 4) % 4,
        }
        noisy = (i // 4) % 2
        faults = [
            "healthy",
            recovery.OPP,
            recovery.FROZEN,
            recovery.RANDOM,
            f"adversarial|closest|step:{70 + (i * 37) % 90}|perm",
        ]
        if size == 8:
            faults.append(recovery.OPP + ";" + recovery.OPP)
        for f in faults:
            yield make_row(
                "corner",
                geom,
                size,
                parse_faults(f),
                0.1 * noisy,
                0.02 * noisy,
                121000 + i,
                "fresh",
            )


@cache
def rows(env, size, which):
    if which == "fresh":
        return list(fresh(size))
    if which == "dev":
        return score.panel(env)
    if which == "monitor":
        used = {r["id"] for r in score.panel(env) + train.selection(env)}
        panel = [r for r in train.missions(env, "dev") if r["id"] not in used]
        assert (env, size, len(panel)) == ("doorway", 8, 232)
        return panel
    result = read_manifest(MANIFEST, env=env, robots=size, split=["test", "heldout"])
    assert len(result) == (768 if env == "corner" else 576)
    return result


class Redirect:
    def __init__(self):
        self.base = weights("baseline")

    def reset(self, b):
        pass

    def act(self, b):
        return teacher(b, self.base)


@lru_cache(maxsize=6)
def load(env, arm, seed, j):
    if arm == "teacher":
        return Redirect(), digest(Path("runs/baseline/policy.pt"))
    if j == 64:
        return run.load(env, arm, seed, j)
    path = folder(env, arm, seed) / f"c{j:02}.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert (data["env"], data["arm"], data["seed"], data["index"]) == (env, arm, seed, j)
    model = train.build(env, arm)
    model.load_state_dict(data["weights"])
    return model.eval(), digest(path)


def shards(env, size, arm, seed, j, which):
    source = rows(env, size, which)
    prefix = OUT / which / f"{env}{size}" / arm / f"s{seed}" / f"c{j:02}"
    if which == "dev" and j <= 64:
        path = train.ROOT / "dev" / env / arm / f"s{seed}" / f"c{j:02}.jsonl"
        yield (path, env, size, arm, seed, j, which, 0)
        return
    if which == "original" and j == 64 and arm != "teacher" and size == base.K[env]:
        prefix = train.ROOT / "scores" / env / arm / f"s{seed}" / "c64"
    for offset in range(0, len(source), 16):
        yield (prefix / f"p{offset:03}.jsonl", env, size, arm, seed, j, which, offset)


def transfer():
    # Fresh seeds first. Interleave handoff and DAgger on the original benchmark.
    for which in ("fresh", "original"):
        for arm in TRANSFER:
            if which == "fresh" and arm not in ("ours", "dagger"):
                continue
            for seed in [-1] if arm == "teacher" else SEEDS:
                for size in SIZES:
                    yield from shards("corner", size, arm, seed, 64, which)


def checkpoints(team):
    env, arm, seed = team
    size = 8 if env == "doorway" else 4
    for j in range(65, 97):
        yield from shards(env, size, arm, seed, j, "dev")
    for j in ENDPOINTS:
        yield from shards(env, size, arm, seed, j, "original")


def evaluate(job):
    path, env, size, arm, seed, j, which, offset = job
    assert OUT in path.parents
    model = load(env, arm, seed, j)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row in rows(env, size, which)[offset : offset + 16]:
            d = score.episode(row, arm, seed, j, 32 if which == "dev" else 100, loaded=model)
            print(json.dumps(d, allow_nan=False, separators=(",", ":")), file=f)
    tmp.replace(path)
    return str(path)


def queue(workers, learners):
    assert 0 < learners < workers
    pre = json.loads((OUT / "preflight.json").read_text())
    assert {tuple(r["team"]) for r in pre} == set(TEAMS)
    todo = deque()
    scores = deque()
    transfer_jobs = list(transfer())
    for job in transfer_jobs:
        if not job[0].exists():
            assert OUT in job[0].parents, job
            scores.append(job)
    for team in TEAMS:
        if (folder(*team) / "done.json").exists():
            scores.extend(j for j in checkpoints(team) if not j[0].exists())
        else:
            todo.append(team)
    start = time.monotonic()
    last = -100
    pending = {}
    completed = 0
    fitcount = 0
    print("new fits", len(todo), "pending score shards", len(scores), flush=True)
    with ProcessPoolExecutor(
        workers, mp_context=get_context("fork"), initializer=score.init
    ) as pool:
        while todo or scores or pending:
            while todo and fitcount < learners and len(pending) < workers:
                team = todo.popleft()
                pending[pool.submit(extend, team)] = team
                fitcount += 1
            while scores and len(pending) < workers:
                pending[pool.submit(evaluate, scores.popleft())] = None
            if time.monotonic() - last >= 45:
                last = time.monotonic()
                print(
                    round(last - start),
                    "s, fitting",
                    fitcount,
                    "remaining fits",
                    len(todo),
                    "scored shards",
                    completed,
                    "queue",
                    len(scores),
                    flush=True,
                )
            done, _ = wait(pending, timeout=45, return_when=FIRST_COMPLETED)
            for fut in done:
                team = pending.pop(fut)
                result = fut.result()
                if team:
                    fitcount -= 1
                    print(round(time.monotonic() - start), "fit complete", team, flush=True)
                    scores.extend(j for j in checkpoints(team) if not j[0].exists())
                else:
                    completed += 1
                    if completed < 4:
                        print("scored", result, flush=True)
    for job in transfer_jobs:
        assert job[0].is_file()
    for team in TEAMS:
        assert all(j[0].is_file() for j in checkpoints(team))
    print("All fits and evaluations complete", flush=True)
    (OUT / "queue.done").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--learners", type=int, default=19)
    args = parser.parse_args()
    queue(args.workers, args.learners)
