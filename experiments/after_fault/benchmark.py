"""Score the rear rule and the frozen learned policy on all original eight-robot doorway test/held-out rows."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import torch

from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.common import missions
from experiments.handoff.evaluate import load
from experiments.longrun.score import episode
from experiments.passage.effort import effort

OUT = Path("results/after_fault")


class Rear(Tracker):
    def act(self, b):
        u = super().act(b)
        return effort(b.obs, self.release > 0, u, "rear")[0]


class Conditional(Tracker):
    """Allow rear effort only if its local predicted benefit is positive at step 110."""

    def reset(self, b):
        super().reset(b)
        self.frames = []
        self.selected = None

    def act(self, b):
        from experiments.after_fault.forks import CHECK, history, models

        u = super().act(b)
        if CHECK - 50 <= b.t <= CHECK and b.t % 10 == 0:
            self.frames.append(b.obs)
        if b.t == CHECK:
            self.selected = models()["value"](history(self.frames, self.release)) > 0
        if self.selected is None:
            return u
        boosted = effort(b.obs, self.release > 0, u, "rear")[0]
        return torch.where(self.selected[..., None], boosted, u)


def evaluate(row, arm):
    torch.set_num_threads(1)
    tracker, sha = load("doorway", "near", -1)
    cls = {"rear": Rear, "value": Conditional, "near": Tracker}[arm]
    controller = cls(tracker.base, THRESHOLD, contact=True)
    if arm == "value":
        sha = hashlib.sha256(sha.encode() + (OUT / "selectors.pt").read_bytes()).hexdigest()
    return episode(row, arm, -1, 0, 100, loaded=(controller, sha))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--arm", choices=("rear", "value", "near"), default="rear")
    args = parser.parse_args()
    rows = missions("doorway", ["test", "heldout"])
    assert len(rows) == 576
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    with (
        ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool,
        (OUT / f"{args.arm}.tmp").open("w") as f,
    ):
        for j, d in enumerate(pool.map(partial(evaluate, arm=args.arm), rows), 1):
            print(json.dumps(d, separators=(",", ":")), file=f, flush=True)
            if j % 48 == 0:
                print(j, len(rows), round(time.monotonic() - t, 1), flush=True)
    (OUT / f"{args.arm}.tmp").replace(OUT / f"{args.arm}.jsonl")


if __name__ == "__main__":
    main()
