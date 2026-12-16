"""CPU queue. Save unbuffered logs for each isolated, resumable training job."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from experiments.longrun.base import EXTRA, ROOT, K, folder


def fit(job):
    name, arm, seed = job
    if (folder(name, arm, seed) / "DONE").is_file():
        return
    module = (
        "plain" if arm.startswith("plain") else "recovery" if arm in ("gru", "memoryless") else "train"
    )
    log = ROOT / "logs" / f"{name}_{arm}_s{seed}.log"
    log.parent.mkdir(exist_ok=True, parents=True)
    with log.open("a") as f:
        print("START", *job, flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", "experiments.longrun." + module, name, arm, str(seed)],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    assert (folder(name, arm, seed) / "DONE").exists()
    print("DONE", *job, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--arms",
        nargs="+",
        default=["mapush", "residual", "contact", "distill", "dagger", "adaptive", "ours", "clone"],
    )
    p.add_argument("--env", nargs="+", default=list(K))
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    a = p.parse_args()
    jobs = [
        (name, arm, seed)
        for arm in a.arms
        for seed in a.seeds
        for name in a.env
        if name == "doorway" or arm not in EXTRA
    ]
    with ThreadPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(fit, j) for j in jobs]):
            f.result()
    print("COMPLETE")
