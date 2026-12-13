"""Compare first entry times, including timeouts and deliveries on the near side."""

import csv
import json
from statistics import mean

from experiments.handoff.common import ROOT


def timing(folder):
    values = []
    for file in sorted(folder.glob("*.json")):
        d = json.loads(file.read_text())
        for c, t in zip(d["cross"], d["finish"]):
            values.append((d["split"], c, t))
    for split in ("test", "heldout"):
        rows = [(c, t) for s, c, t in values if s == split]
        entered = [c for c, t in rows if c]
        failed = [c for c, t in rows if c and not t]
        reached = [c for c, t in rows if c and t]
        yield [
            folder.parent.name,
            folder.name,
            split,
            len(rows),
            len(entered),
            len(failed),
            sum(c >= 200 for c in failed),
            sum(bool(t and not c) for c, t in rows),
            mean(c or t or 300 for c, t in rows),
            mean(entered),
            mean(failed) if failed else "",
            mean(reached),
        ]


if __name__ == "__main__":
    with (ROOT / "tables" / "timing.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "seed",
                "split",
                "episodes",
                "entered",
                "failed_after_entry",
                "entered_after_199_and_failed",
                "delivered_without_entry",
                "capped_entry_or_finish",
                "entry_mean",
                "entry_for_failures",
                "entry_for_deliveries",
            ]
        )
        for folder in sorted((ROOT / "scores" / "doorway").glob("*/s*")):
            w.writerows(timing(folder))
