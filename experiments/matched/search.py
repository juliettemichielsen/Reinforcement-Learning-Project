"""Run all independent tuning trials. No training-seed results are read here."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

from experiments.matched.train import ARMS, RATES, TUNE, choose, fit, folder


def run(workers):
    started = time.monotonic()
    pairs = [(n, a) for n, arms in ARMS.items() for a in arms]
    pairs.sort(
        key=lambda p: [
            "plain",
            "res_contact",
            "residual",
            "mapush",
            "distill",
            "dagger",
            "ours",
            "gru",
        ].index(p[1])
    )
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        jobs = {}
        for name, arm in pairs:
            for v in range(len(RATES)):
                for seed in TUNE:
                    if not (folder(name, arm, seed, v) / "done.json").exists():
                        key = (name, arm, seed, v)
                        jobs[pool.submit(fit, *key)] = key
        for done in as_completed(jobs):
            done.result()
            print(round(time.monotonic() - started), *jobs[done], flush=True)
    for name, arm in pairs:
        choose(name, arm)
    print("SEARCH COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    run(parser.parse_args().workers)
