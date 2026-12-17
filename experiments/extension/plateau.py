"""Continue the three unresolved doorway baselines in a separate copy of the 24M workspace."""

import argparse
import json
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from statistics import mean

import torch

from experiments.extension import continue_fit as fit
from experiments.extension import queue as q
from experiments.extension import report
from experiments.handoff.report import save
from experiments.longrun import base, score
from experiments.longrun.report import digest, records
from experiments.matched import train
from experiments.matched.report import drift

ARMS = ("plain", "mapush", "residual")
ENV = "doorway"
FIRST = 96  # nominal 24M, with one index per nominal 250k steps
SPAN = 16
OUT = fit.OUT / "plateau"


def preflight():
    assert (fit.OUT / "continuation-only").is_file(), "Use an isolated copy of Phase 2"
    audited = []
    for arm in ARMS:
        for seed in range(5):
            team = ENV, arm, seed
            root = fit.folder(*team)
            model, opts, state = fit.read_state(team)
            endpoint = root / "c96.pt"
            ck = torch.load(endpoint, map_location="cpu", weights_only=True)
            i = state["i"]
            assert i == max(fit.marks(ENV)) == 606
            assert (ck["env"], ck["arm"], ck["seed"], ck["rate"], ck["index"], ck["steps"]) == (
                *team,
                state["rate"],
                FIRST,
                i * base.B[ENV],
            )
            assert all(torch.equal(x, ck["weights"][k]) for k, x in model.state_dict().items())
            assert all(torch.isfinite(x).all() for x in model.parameters())
            history = state["history"]
            assert history == list(records(root / "progress.jsonl"))
            stream = fit.schedule(ENV, seed, FIRST + SPAN)
            assert stream[:i] == fit.schedule(ENV, seed)
            assert [x["i"] for x in history] == list(range(1, i + 1))
            assert all(
                (x["mission"], x["start"]) == (r["id"], r["seed"])
                for x, r in zip(history, stream[:i], strict=True)
            )
            assert state["rng"].numel() and state["py"]
            audited.append(
                {
                    "team": team,
                    "batch": i,
                    "rate": state["rate"],
                    "optimizers": len(opts),
                    "resume": digest(root / "resume.pt"),
                    "policy": digest(endpoint),
                }
            )
    assert len(q.rows(ENV, 8, "monitor")) == 232
    assert len(q.rows(ENV, 8, "original")) == 576
    train.write(OUT / "preflight.json", audited)
    print("Verified", len(audited), "24M optimizer and policy pairs", flush=True)


def checks(curves, broad, j):
    """Only development observations enter the stopping rule."""
    short = [
        mean(c[k] for k in range(j - 3, j + 1)) - mean(c[k] for k in range(j - 7, j - 3))
        for c in curves
    ]
    long = [c[j] - c[j - SPAN] for c in broad]
    return {"recent": drift(short), "four_million": drift(long)}


def stable(previous, current):
    return previous is not None and all(
        d["status"] == "stable" for check in (previous, current) for d in check.values()
    )


def evaluate(job, deadline):
    if time.monotonic() >= deadline:
        return None
    return q.evaluate(job)


def stage(pool, arm, j, deadline):
    pending = set()

    # Keep scoring concurrent with the five independent fits. Never score a partial fit.
    def submit(seed, index, panel):
        for job in q.shards(ENV, 8, arm, seed, index, panel):
            if not job[0].exists():
                pending.add(pool.submit(evaluate, job, deadline))

    fits = {}
    for seed in range(5):
        future = pool.submit(fit.extend, (ENV, arm, seed), j, deadline)
        pending.add(future)
        fits[future] = seed
    for seed in range(5):
        submit(seed, j - SPAN, "monitor")
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            if future.result() is None:
                return False
            if future in fits:
                seed = fits[future]
                print("Trained", arm, seed, j // 4, "M", flush=True)
                for index in range(j - SPAN + 1, j + 1):
                    submit(seed, index, "dev")
                submit(seed, j, "monitor")
                submit(seed, j, "original")
    return True


def delivery(arm, seed, index, panel, starts):
    data = report.scored(ENV, 8, arm, seed, index, panel, starts)
    assert len(data) == len(q.rows(ENV, 8, panel))
    return (
        100 * sum(x["delivered"] for x in data.values()) / sum(x["episodes"] for x in data.values())
    )


def summarize(arm, j, previous, dest):
    curves, broad, endpoints, work, starts = [], [], [], [], {}
    for seed in range(5):
        curves.append(
            {k: delivery(arm, seed, k, "dev", starts) for k in range(j - SPAN + 1, j + 1)}
        )
        broad.append({k: delivery(arm, seed, k, "monitor", starts) for k in (j - SPAN, j)})
        log = list(records(fit.folder(ENV, arm, seed) / "progress.jsonl"))
        assert len(log) == max(fit.marks(ENV, j))
        work.append(
            {
                "arm": arm,
                "seed": seed,
                "budget": j // 4,
                "scheduled": len(log) * base.B[ENV],
                "live": sum(x["live"] for x in log),
                "updates": sum(x["updates"] for x in log),
                "seconds": log[-1]["seconds"],
                "monitor": broad[-1][j],
            }
        )
    current = checks(curves, broad, j)
    stop = stable(previous, current)
    # Retrospective benchmark check. Neither test nor held-out scores change the decision.
    for seed in range(5):
        endpoints.extend(report.endpoint(ENV, 8, arm, seed, j, "original", starts))
    prior = (
        report.read(fit.OUT / "tables/extended_seeds.csv")
        if j == FIRST + SPAN
        else report.read(dest / f"endpoints_{j // 4 - 4}.csv")
    )

    def test_values(table, budget):
        return {
            int(x["seed"]): float(x["delivery"])
            for x in table
            if x["setting"] == ENV
            and x["arm"] == arm
            and int(x["budget"]) == budget
            and x["split"] == "test"
            and x["group"] == "all"
        }

    old, new = test_values(prior, j // 4 - 4), test_values(endpoints, j // 4)
    test = drift([new[s] - old[s] for s in range(5)])
    save(dest, f"endpoints_{j // 4}.csv", endpoints)
    save(dest, f"work_{j // 4}.csv", work)
    save(
        dest,
        f"curves_{j // 4}.csv",
        [
            {"arm": arm, "seed": s, "index": k, "delivery": y}
            for s, curve in enumerate(curves)
            for k, y in curve.items()
        ],
    )
    decision = {
        "arm": arm,
        "budget": j // 4,
        "checks": current,
        "plateau": stop,
        "test_mean": mean(new.values()),
        "test_change": test,
        "test_supports_plateau": stop and test["status"] == "stable",
    }
    train.write(dest / f"decision_{j // 4}.json", decision)
    print(json.dumps(decision), flush=True)
    return decision


def run(arm, workers, seconds, max_m):
    assert (fit.OUT / "continuation-only").is_file()
    assert len(json.loads((OUT / "preflight.json").read_text())) == 15
    deadline = time.monotonic() + seconds
    dest = OUT / arm
    dest.mkdir(exist_ok=True, parents=True)
    j = FIRST + SPAN
    previous = None
    with ProcessPoolExecutor(
        workers, mp_context=get_context("fork"), initializer=score.init
    ) as pool:
        while True:
            path = dest / f"decision_{j // 4}.json"
            if path.exists():
                decision = json.loads(path.read_text())
            else:
                if time.monotonic() >= deadline or not stage(pool, arm, j, deadline):
                    train.write(dest / "status.json", {"status": "budget_pause", "next_m": j // 4})
                    return
                decision = summarize(arm, j, previous, dest)
            if decision["plateau"]:
                train.write(
                    dest / "status.json",
                    {
                        "status": "development_plateau",
                        "at_m": j // 4,
                        "test_supports_plateau": decision["test_supports_plateau"],
                    },
                )
                return
            if j // 4 >= max_m:
                train.write(dest / "status.json", {"status": "cap_reached", "at_m": j // 4})
                return
            previous = decision["checks"]
            j += SPAN


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=(*ARMS, "preflight"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--max-m", type=int, choices=range(28, 45, 4), default=36)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.arm == "preflight":
        preflight()
    elif args.seconds is None or args.seconds <= 0:
        parser.error("specify the available runtime in seconds")
    else:
        run(args.arm, args.workers, args.seconds, args.max_m)
