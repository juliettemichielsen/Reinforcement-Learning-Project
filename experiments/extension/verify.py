"""Check the published tables with the Python standard library. No simulator required."""

import csv
from pathlib import Path
from statistics import mean, stdev

TABLES = "extension/tables"
SEEDS = set("01234")
ACTORS = {f"extension_open_{i}" for i in range(7101, 7106)}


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
    convergence()
    recovery()
    diagnostics()
