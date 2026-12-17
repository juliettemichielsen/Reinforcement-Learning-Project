"""Check the published tables with the Python standard library. No simulator required."""

import csv
from pathlib import Path
from statistics import mean, stdev

TABLES = "extension/tables"
SEEDS = set("01234")
ACTORS = {f"extension_open_{i}" for i in range(7101, 7106)}
DOORWAY_PANELS = {
    ("test", "all"): 528,
    ("test", "healthy"): 48,
    ("test", "faulted"): 480,
    ("test", "opposing start"): 48,
    ("test", "start frozen"): 48,
    ("test", "start random"): 48,
    ("test", "two"): 64,
    ("heldout", "all"): 48,
}


def read(name):
    with (Path("results") / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def select(rows, **keys):
    return [r for r in rows if all(r[k] == v for k, v in keys.items())]


def check_mean(rows, summary, fields, *, actors=False):
    unit, expected = ("actor", ACTORS) if actors else ("seed", SEEDS)
    assert len(rows) == 5 and {r[unit] for r in rows} == expected, summary
    for key in fields:
        value = mean(float(r[key]) for r in rows)
        assert abs(value - float(summary[key])) < 0.000002, (key, value, summary)


def endpoints():
    for table, seeds, budget, group in (
        ("endpoints", "extended_seeds", "24", "all"),
        ("transfer", "transfer_seeds", "16", "faulted"),
    ):
        data = read(f"{TABLES}/{seeds}")
        print(f"\n{budget}M delivery on eight-robot missions ({group})")
        endpoints = select(read(f"{TABLES}/{table}"), size="8", budget=budget)
        arms = (
            {"plain", "mapush", "residual", "res_contact"}
            if budget == "24"
            else {"plain", "ours", "clone", "dagger"}
        )
        for split in ("test", "heldout"):
            assert {r["arm"] for r in select(endpoints, split=split, group=group)} == arms
        for row in endpoints:
            if row["split"] == "fresh":
                continue
            rows = select(data, **{k: row[k] for k in ("budget", "size", "arm", "split", "group")})
            check_mean(rows, row, ["delivery", "entry"])
            if row["group"] == group:
                print(row["split"], row["arm"], row["delivery"])


def corner_transfer():
    counts = read(f"{TABLES}/corner8_paired_seeds")
    summary = read(f"{TABLES}/corner8_paired")
    missions = {
        ("test", "all"): 704,
        ("test", "healthy"): 64,
        ("test", "faulted"): 640,
        ("test", "opposing start"): 64,
        ("test", "start frozen"): 64,
        ("test", "start random"): 64,
        ("test", "two"): 128,
        ("heldout", "all"): 64,
    }
    assert len(summary) == len(missions)
    assert {(r["split"], r["group"]) for r in summary} == missions.keys()
    assert len(counts) == len(summary) * len(SEEDS)
    print("\nEight-robot corner (handoff minus routed residual PPO, pp)")
    test = {}
    for row in summary:
        pairs = select(counts, split=row["split"], group=row["group"])
        assert len(pairs) == 5 and {r["seed"] for r in pairs} == SEEDS
        assert int(row["missions"]) == missions[row["split"], row["group"]]
        n = int(row["missions"]) * 100
        assert int(row["attempts_per_method"]) == n * len(pairs)
        gains = {}
        for r in pairs:
            both = int(r["both"])
            h, p = int(r["handoff_only"]), int(r["residual_only"])
            neither = int(r["neither"])
            assert min(both, h, p, neither) >= 0
            assert both + h + p + neither == int(r["attempts"]) == n
            assert both + h == int(r["handoff"]) and both + p == int(r["residual"])
            gains[r["seed"]] = 100 * (h - p) / n
            assert abs(gains[r["seed"]] - float(r["handoff_minus_residual_pp"])) < 1e-6
        for arm in ("handoff", "residual"):
            rates = [100 * int(r[arm]) / n for r in pairs]
            assert abs(mean(rates) - float(row[f"{arm}_pct"])) < 1e-6
            assert abs(stdev(rates) - float(row[f"{arm}_sd"])) < 1e-6
        delta, low, high = paired_interval(gains.values())
        for key, value in zip(
            ("handoff_minus_residual_pp", "ci95_lo", "ci95_hi"), (delta, low, high)
        ):
            assert abs(value - float(row[key])) < 1e-6, (row, key)
        print(row["split"], row["group"], f"{delta:+.2f} [{low:+.2f}, {high:+.2f}]")
        if row["split"] == "test":
            test[row["group"]] = gains
    extra = [test["opposing start"][s] - test["healthy"][s] for s in SEEDS]
    delta, low, high = paired_interval(extra)
    print(f"Opposition penalty reduction {delta:+.2f} [{low:+.2f}, {high:+.2f}]")


def paired_interval(values):
    assert len(values) == 5
    delta = mean(values)
    margin = 2.7764451052 * stdev(values) / len(values) ** 0.5
    return delta, delta - margin, delta + margin


def contact_differences(counts):
    assert len(counts) == len(DOORWAY_PANELS) * len(ACTORS)
    rates = {}
    for panel, missions in DOORWAY_PANELS.items():
        split, group = panel
        rows = sorted(select(counts, split=split, group=group), key=lambda r: int(r["pusher"]))
        assert len(rows) == 5 and {f"extension_open_{r['pusher']}" for r in rows} == ACTORS
        n = missions * 100
        assert all(int(r["attempts"]) == n for r in rows)
        rates[panel] = {}
        for arm in ("res_contact", "plain", "contact", "rear"):
            hits = [int(r[arm]) for r in rows]
            assert all(0 <= h <= n for h in hits)
            rates[panel][arm] = [100 * h / n for h in hits]
    for ref in ("plain", "contact", "rear"):
        gains = {}
        for (split, group), panel in rates.items():
            residual, control = panel["res_contact"], panel[ref]
            diffs = [a - b for a, b in zip(residual, control)]
            gains[split, group] = diffs
            delta, low, high = paired_interval(diffs)
            yield {
                "reference": ref,
                "split": split,
                "group": group,
                "res_contact_pct": mean(residual),
                "reference_pct": mean(control),
                "mean_pp": delta,
                "ci95_lo": low,
                "ci95_hi": high,
                "wins": sum(d > 0 for d in diffs),
            }
        penalty = [a - b for a, b in zip(gains["test", "opposing start"], gains["test", "healthy"])]
        delta, low, high = paired_interval(penalty)
        print(f"{ref} opposition penalty reduction {delta:+.2f} [{low:+.2f}, {high:+.2f}]")


def contact_pushers():
    counts = read(f"{TABLES}/contact_pusher_counts")
    summary = read(f"{TABLES}/contact_pusher_paired")
    print("\nFive open-floor pushers at 16M (contact residual minus reference, pp)")
    for expected, row in zip(contact_differences(counts), summary, strict=True):
        for key, value in expected.items():
            if isinstance(value, str):
                assert row[key] == value
            else:
                assert abs(float(row[key]) - value) < 1e-6, (row, key)
        if row["group"] == "all":
            print(row["split"], row["reference"], row["mean_pp"], row["wins"], "of 5")


def stable(rows, metric):
    values = [float(r[metric]) for r in rows]
    half_width = 2.776445 * stdev(values) / len(values) ** 0.5
    return abs(mean(values)) + half_width <= 2


def convergence():
    seeds = read(f"{TABLES}/convergence_seeds")
    previous = {}
    print("\nLater doorway checkpoints (development plateau)")
    for row in read(f"{TABLES}/convergence"):
        arm, budget = row["method"], row["steps_m"]
        rows = select(seeds, method=arm, steps_m=budget)
        check_mean(rows, row, ["test_pct", "heldout_pct"])
        prior, passed = previous.get(arm, (24, False))
        assert int(budget) == prior + 4
        current = stable(rows, "dev_recent_pp") and stable(rows, "dev_4m_pp")
        stop = passed and current
        assert str(stop) == row["two_intervals_stable"]
        assert str(stop and stable(rows, "test_change_pp")) == row["test_supports_plateau"]
        previous[arm] = int(budget), current
        print(arm, budget + "M", row["test_pct"], stop)


def recovery():
    data = read("recovery/by_pusher")
    print("\nIndependent pushers (delivery, wall steps, squared drive)")
    means = read("recovery/benchmark")
    for split in ("test", "heldout"):
        assert len(select(means, split=split, group="all")) == 8
        pairs = {
            arm: {
                r["actor"]: float(r["delivery"])
                for r in select(data, split=split, group="all", arm=arm)
            }
            for arm in ("rear", "ungated")
        }
        gains = [pairs["ungated"][a] - pairs["rear"][a] for a in ACTORS]
        print(split, "pushers improved", sum(d > 0 for d in gains), "of", len(gains))
    for row in means:
        rows = select(data, **{k: row[k] for k in ("split", "group", "arm")})
        check_mean(rows, row, ["delivery", "entry", "wall", "drive", "success_steps"], actors=True)
        if row["group"] == "all" and row["arm"] in ("rear", "history", "ungated"):
            print(row["split"], row["arm"], row["delivery"], row["wall"], row["drive"])
    for arm in ("rear", "rotate"):
        rows = select(read("recovery/spatial"), arm=arm, condition="opposed")
        assert len(rows) == 5 and {r["actor"] for r in rows} == ACTORS
        print(
            arm, sum(int(r["delivered"]) for r in rows), "of", sum(int(r["attempts"]) for r in rows)
        )


def diagnostics():
    print("\nCorner supervision (mean test delivery at each retained-label cap)")
    data = read("supervision/efficiency")
    assert len(data) == 45
    for cap in ("32000", "128000", "512000"):
        for arm in ("ours", "dagger", "clone"):
            rows = select(data, cap=cap, arm=arm)
            assert {r["seed"] for r in rows} == SEEDS and all(r["labels"] == cap for r in rows)
            print(cap, arm, round(mean(float(r["test"]) for r in rows), 3))
    print("\nCommon-history opposition (restored, lost to opposition, new losses)")
    for row in select(read("after_fault/transitions"), condition="adversarial"):
        assert int(row["restored"]) + int(row["other_gains"]) - int(row["new_losses"]) == int(
            row["net"]
        )
        print(row["arm"], row["restored"], row["healthy_only"], row["new_losses"])
    print("\nPassage (wall steps, contact of at least 100 steps in %, deliveries per 1k steps)")
    for row in select(read("deadline/passage"), group="all"):
        assert int(row["n"]) == 6400
        rate = 1000 * int(row["delivered_n"]) / (int(row["n"]) * float(row["steps"]))
        assert abs(rate - float(row["deliveries_per_1k"])) < 1e-6
        if row["arm"] in ("rear", "plain"):
            print(row["arm"], row["touch_steps"], row["continuous_100"], row["deliveries_per_1k"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions by removing -O")
    endpoints()
    corner_transfer()
    contact_pushers()
    convergence()
    recovery()
    diagnostics()
