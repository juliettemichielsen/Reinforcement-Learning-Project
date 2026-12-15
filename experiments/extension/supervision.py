"""Train and score the 45 corner supervision fits in parallel."""

import argparse
import json
import shutil
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import cache
from multiprocessing import get_context

import torch

from experiments.extension import budget, evidence
from experiments.longrun import score
from experiments.longrun.report import digest
from experiments.matched import train


def teams():
    return [(a, s, c) for c in budget.CAPS for s in range(5) for a in budget.ARMS]


def folder(team):
    arm, seed, cap = team
    return budget.ROOT / arm / f"s{seed}" / str(cap)


@cache
def rows(j):
    dev = score.panel("corner")
    if j == 64:
        end = train.missions("corner", ["test", "heldout"])
        assert len(end) == 768
        return dev + end
    return dev


def parts(team):
    root = folder(team)
    for j in range(1, 64):
        yield team, j, 0, root / f"eval{j:02}.jsonl"
    for start in range(0, len(rows(64)), 16):
        yield team, 64, start, root / "parts" / f"p{start:03}.jsonl"


def score_part(team, j, start, dest):
    arm, seed, cap = team
    p = folder(team) / f"c{j:02}.pt"
    d = torch.load(p, map_location="cpu", weights_only=True)
    assert (d["env"], d["arm"], d["seed"], d["cap"], d["index"]) == ("corner", arm, seed, cap, j)
    model = train.build("corner", arm)
    model.load_state_dict(d["weights"])
    loaded = model.eval(), digest(p)
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row in rows(j)[start : start + 16]:
            n = 32 if row["split"] == "dev" else 100
            rec = score.episode(row, arm, seed, j, n, loaded=loaded)
            print(json.dumps(rec, allow_nan=False, separators=(",", ":")), file=f)
    tmp.replace(dest)


def assemble(team):
    dest = folder(team) / "eval64.jsonl"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as out:
        for _, j, _, part in parts(team):
            if j == 64:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out)
    tmp.replace(dest)


def run(workers):
    assert workers >= 3
    todo, ready = deque(), deque()
    for team in teams():
        if (folder(team) / "done.json").is_file():
            ready.extend(p for p in parts(team) if not p[-1].exists())
        else:
            todo.append(team)
    print(f"{len(todo)} fits pending, {len(teams()) - len(todo)} restored", flush=True)
    start = time.monotonic()
    last = -60
    pending = {}
    fitting = 0
    scored = 0
    with ProcessPoolExecutor(
        workers, mp_context=get_context("fork"), initializer=score.init
    ) as pool:
        while todo or ready or pending:
            while todo and fitting < workers - 2 and len(pending) < workers:
                team = todo.popleft()
                pending[pool.submit(budget.fit, *team)] = team
                fitting += 1
            while ready and len(pending) < workers:
                pending[pool.submit(score_part, *ready.popleft())] = None
            elapsed = int(time.monotonic() - start)
            if elapsed - last >= 45:
                last = elapsed
                print(
                    elapsed,
                    "s, fitting",
                    fitting,
                    "waiting",
                    len(todo),
                    "new score files",
                    scored,
                    "queued",
                    len(ready),
                    flush=True,
                )
            done, _ = wait(pending, timeout=45, return_when=FIRST_COMPLETED)
            for future in done:
                team = pending.pop(future)
                future.result()
                if team is None:
                    scored += 1
                else:
                    fitting -= 1
                    print("fit complete", team, flush=True)
                    ready.extend(p for p in parts(team) if not p[-1].exists())
    for team in teams():
        assemble(team)
    evidence.supervision()
    print("All 45 fits and evaluations verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=30)
    run(parser.parse_args().workers)
