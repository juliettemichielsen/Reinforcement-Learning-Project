"""Rebuild completed continuation milestones from the scored mission batches."""

import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.extension import continue_fit as fit
from experiments.extension import plateau, queue, report
from experiments.handoff.report import save
from experiments.matched.report import drift


def rebuild(source):
    fit.OUT = queue.OUT = source
    report.TABLES.mkdir(parents=True, exist_ok=True)
    starts = {}
    rows, decisions = [], []
    baseline = report.read(source / "tables/extended_seeds.csv")
    for arm in plateau.ARMS:
        folder = source / "plateau" / arm
        previous = None
        last = {
            int(r["seed"]): float(r["delivery"])
            for r in baseline
            if r["arm"] == arm
            and r["budget"] == "24"
            and r["split"] == "test"
            and r["group"] == "all"
        }
        files = sorted(folder.glob("decision_*.json"))
        assert files, f"No completed milestones for {arm}"
        for i, path in enumerate(files, 1):
            saved = json.loads(path.read_text())
            j = plateau.FIRST + i * plateau.SPAN
            assert (saved["arm"], saved["budget"]) == (arm, j // 4)
            milestone = []
            for seed in queue.SEEDS:
                curve = [plateau.delivery(arm, seed, k, "dev", starts) for k in range(j - 7, j + 1)]
                delta = plateau.delivery(arm, seed, j, "monitor", starts) - plateau.delivery(
                    arm, seed, j - plateau.SPAN, "monitor", starts
                )
                data = report.scored("doorway", 8, arm, seed, j, "original", starts).values()
                test = mean(r["delivered"] for r in data if r["split"] == "test")
                held = mean(r["delivered"] for r in data if r["split"] == "heldout")
                milestone.append(
                    {
                        "method": arm,
                        "steps_m": j // 4,
                        "seed": seed,
                        "test_pct": test,
                        "heldout_pct": held,
                        "dev_recent_pp": mean(curve[4:]) - mean(curve[:4]),
                        "dev_4m_pp": delta,
                        "test_change_pp": test - last[seed],
                    }
                )
                last[seed] = test
            checks = {
                k: drift([r[col] for r in milestone])
                for k, col in (("recent", "dev_recent_pp"), ("four_million", "dev_4m_pp"))
            }
            stop = plateau.stable(previous, checks)
            supported = (
                stop and drift([r["test_change_pp"] for r in milestone])["status"] == "stable"
            )
            assert stop == saved["plateau"] and supported == saved["test_supports_plateau"]
            assert all(v["status"] == saved["checks"][k]["status"] for k, v in checks.items())
            assert abs(mean(last.values()) - saved["test_mean"]) < 1e-6
            decisions.append(
                {
                    "method": arm,
                    "steps_m": j // 4,
                    "test_pct": mean(last.values()),
                    "heldout_pct": mean(r["heldout_pct"] for r in milestone),
                    "two_intervals_stable": stop,
                    "test_supports_plateau": supported,
                }
            )
            rows.extend(milestone)
            previous = checks
    save(report.TABLES, "convergence_seeds.csv", rows)
    save(report.TABLES, "convergence.csv", decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=fit.OUT)
    rebuild(parser.parse_args().source)
