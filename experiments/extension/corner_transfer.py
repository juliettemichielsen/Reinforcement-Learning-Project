"""Compare the 16M four-robot handoff and routed residual policies with eight robots."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import mean, stdev

from experiments.extension import queue, report
from experiments.handoff.report import groups, save
from experiments.longrun import score
from experiments.longrun.report import interval

TEST_GROUPS = ("all", "healthy", "faulted", "opposing start", "start frozen", "start random", "two")
PANELS = [("test", group) for group in TEST_GROUPS] + [("heldout", "all")]


def paired_counts(seed, rows, residual, handoff):
    totals = defaultdict(Counter)
    for row in rows:
        r, h = residual[row["id"]], handoff[row["id"]]
        if "|step:0|" in row["faults"] and ";" not in row["faults"]:
            assert r["triggers"] == h["triggers"] and r["victim"] == h["victim"]
        outcomes = Counter((x > 0, y > 0) for x, y in zip(r["finish"], h["finish"], strict=True))
        for group in groups("corner", row):
            key = row["split"], group
            if key in PANELS:
                totals[key].update(outcomes)

    for (split, group), counts in totals.items():
        both = counts[True, True]
        h_only, r_only = counts[False, True], counts[True, False]
        yield dict(
            split=split,
            group=group,
            seed=seed,
            attempts=counts.total(),
            residual=both + r_only,
            handoff=both + h_only,
            both=both,
            handoff_only=h_only,
            residual_only=r_only,
            neither=counts[False, False],
            handoff_minus_residual_pp=100 * (h_only - r_only) / counts.total(),
        )


def tables():
    starts, panels = {}, defaultdict(list)
    rows = queue.rows("corner", 8, "paired")
    for seed in queue.SEEDS:
        residual, handoff = (
            report.scored("corner", 8, arm, seed, 64, "paired", starts)
            for arm in ("residual", "ours")
        )
        for row in paired_counts(seed, rows, residual, handoff):
            panels[row["split"], row["group"]].append(row)

    summary, seeds = [], []
    for split, group in PANELS:
        pairs = panels[split, group]
        seeds.extend(pairs)
        n = pairs[0]["attempts"]
        rs = [100 * p["residual"] / n for p in pairs]
        hs = [100 * p["handoff"] / n for p in pairs]
        gain, lo, hi = interval([p["handoff_minus_residual_pp"] for p in pairs])
        summary.append(
            dict(
                split=split,
                group=group,
                missions=n // 100,
                attempts_per_method=n * len(pairs),
                residual_pct=mean(rs),
                residual_sd=stdev(rs),
                handoff_pct=mean(hs),
                handoff_sd=stdev(hs),
                handoff_minus_residual_pp=gain,
                ci95_lo=lo,
                ci95_hi=hi,
            )
        )
    return summary, seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions by removing -O")
    jobs = [
        job
        for seed in queue.SEEDS
        for arm in ("residual", "ours")
        for job in queue.shards("corner", 8, arm, seed, 64, "paired")
    ]
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("spawn"), initializer=score.init
    ) as pool:
        for i, _ in enumerate(pool.map(queue.evaluate, jobs), 1):
            if i % 24 == 0:
                print(f"Scored {i}/{len(jobs)} batches", flush=True)
    summary, seeds = tables()
    out = queue.OUT / "paired"
    save(out, "corner8_paired.csv", summary)
    save(out, "corner8_paired_seeds.csv", seeds)
    print(f"Saved paired corner results to {out}")


if __name__ == "__main__":
    main()
