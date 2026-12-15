"""Audit missing/duplicate scores, provenance, paired starts, and the locked contrasts."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.extension import queue as q
from experiments.extension.continue_fit import ARMS, OUT, folder, marks, schedule
from experiments.handoff import report as old
from experiments.longrun import base
from experiments.longrun.report import digest, interval, records
from experiments.matched import train
from experiments.matched.report import drift

TABLES = OUT / "tables"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def scored(env, size, arm, seed, j, which, starts):
    teams = q.rows(env, size, which)
    if arm == "teacher":
        model = Path("runs/baseline/policy.pt")
    else:
        model = (train.folder if j == 64 else folder)(env, arm, seed) / f"c{j:02}.pt"
    sha = digest(model)
    data = [d for shard in q.shards(env, size, arm, seed, j, which) for d in records(shard[0])]
    assert len(teams) == len(data) == len({d["id"] for d in data})
    by_id = {r["id"]: r for r in teams}
    for d in data:
        row = by_id[d["id"]]
        assert (d["arm"], d["seed"], d["index"], d["split"], d["model"]) == (
            arm,
            seed,
            j,
            row["split"],
            sha,
        )
        assert d["initial"] == starts.setdefault((size, d["id"]), d["initial"])
        n = d["episodes"]
        assert n == (32 if which == "dev" else 100) and 0 <= d["delivered"] <= n
        if which in ("dev", "monitor"):
            continue
        assert len(d["finish"]) == len(d["cross"]) == n
        assert d["delivered"] == sum(t > 0 for t in d["finish"])
        assert d["crossed"] == sum(t > 0 for t in d["cross"])
        assert all(
            0 <= t <= base.H[env] and 0 <= c <= (t or base.H[env])
            for c, t in zip(d["cross"], d["finish"])
        )
        assert len(d["triggers"]) == len(d["victim"]) == 1 + row["faults"].count(";")
        for ts, ids in zip(d["triggers"], d["victim"]):
            assert len(ts) == len(ids) == n
            assert all(
                -1 <= t < (end or base.H[env]) and (t < 0 or 0 <= r < size)
                for t, r, end in zip(ts, ids, d["finish"])
            )
        if row["faults"] == "healthy":
            assert set(d["triggers"][0]) == {-1}
        if which == "fresh" and ";" in row["faults"]:
            assert all(t == 0 for ts in d["triggers"] for t in ts)
            assert all(a != b for a, b in zip(*d["victim"]))
    return {d["id"]: d for d in data}


def endpoint(env, size, arm, seed, j, which, starts):
    data = scored(env, size, arm, seed, j, which, starts)
    rows = q.rows(env, size, which)
    twins = {old.twinspec(r): data[r["id"]] for r in rows if r["faults"] == "healthy"}
    groups = defaultdict(list)
    for row in rows:
        cell = old.summarize(row, data[row["id"]], twins[old.twinspec(row)])
        for group in old.groups(env, row):
            if which == "fresh" and ";" in row["faults"] and group != "two":
                continue
            groups[row["split"], group].append(cell)
            if group in ("all", "healthy", "faulted", "opposing start", "two"):
                groups[row["split"], f"{group} reset {row['seed']}"].append(cell)
    return [
        dict(
            setting=env,
            size=size,
            split=split,
            group=g,
            arm=arm,
            seed=seed,
            budget=0 if arm == "teacher" else j // 4,
            **old.aggregate(v),
        )
        for (split, g), v in groups.items()
    ]


def contrast(table, split, group):
    # Crossed resampling retains an entire block of matched starts per reset.
    value = {
        (r["size"], r["arm"], r["seed"], r["group"]): r["delivery"]
        for r in table
        if r["split"] == split
    }

    def gap(size, s, label):
        return value[size, "ours", s, label] - value[size, "dagger", s, label]

    def matrix(size):
        label = ("two" if size == 8 else "opposing start") if group == "equal fraction" else group
        labels = [f"{label} reset {121000 + i}" for i in range(24)] if split == "fresh" else [label]
        return np.array([[gap(size, s, g) for g in labels] for s in q.SEEDS])

    four, eight = matrix(4), matrix(8)
    for effect, x in (("gap4", four), ("gap8", eight), ("retention", eight - four)):
        est, lo, hi = interval(x.mean(1).tolist())
        row = {
            "split": split,
            "group": group,
            "effect": effect,
            "delta_pp": est,
            "fit_low": lo,
            "fit_high": hi,
            "crossed_low": None,
            "crossed_high": None,
        }
        if split == "fresh":
            rng = np.random.default_rng(19461)
            y = x[rng.integers(5, size=(10000, 5, 1)), rng.integers(24, size=(10000, 1, 24))].mean(
                (1, 2)
            )
            row["crossed_low"], row["crossed_high"] = np.quantile(y, [0.025, 0.975])
        yield row


def summaries(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["group"] in (
            "all",
            "healthy",
            "faulted",
            "opposing start",
            "two",
            "event single",
            "early",
        ):
            groups[
                tuple((k, r[k]) for k in ("setting", "size", "split", "group", "arm", "budget"))
            ].append(r)
    result = []
    for keys, v in groups.items():
        r = dict(keys)
        for key in ("delivery", "trigger_coverage", "cost_pp", "entry", "success_steps"):
            a = [float(x[key]) for x in v if x[key] not in ("", None)]
            r[key] = mean(a) if a else None
        r["fits"] = len(v) if v[0]["seed"] != -1 else 0
        result.append(r)
    return result


def transfer(starts, fresh_only=False):
    cells = dict.fromkeys(job[1:7] for job in q.transfer() if not fresh_only or job[6] == "fresh")
    table = [r for args in cells for r in endpoint(*args, starts)]
    tests = []
    for split in ("test", "heldout", "fresh"):
        for g in ("all", "faulted", "healthy", "opposing start", "two", "equal fraction"):
            if g == "equal fraction" and split != "fresh" or g == "two" and split == "fresh":
                continue
            if (
                not any(r["split"] == split and r["group"] == g for r in table)
                and g != "equal fraction"
            ):
                continue
            tests.extend(contrast(table, split, g))
    old.save(TABLES, "transfer_seeds.csv", table)
    old.save(TABLES, "transfer.csv", summaries(table))
    old.save(TABLES, "contrasts.csv", tests)


def stability(starts):
    points, work, tests, verdict = [], [], [], []
    table = [
        dict(
            r,
            size=base.K[r["setting"]],
            seed=int(r["seed"]),
            budget=16,
            delivery=float(r["delivery"]),
        )
        for r in read(train.ROOT / "tables/seeds.csv")
        if r["budget"] == "16" and r["arm"] in ARMS[r["setting"]]
    ]
    curves = defaultdict(list)
    for r in read(train.ROOT / "tables/curves.csv"):
        if r["arm"] in ARMS[r["setting"]]:
            curves[r["setting"], r["arm"], int(r["seed"])].append(float(r["delivery"]))
            points.append(r)
    for team in q.TEAMS:
        env, arm, seed = team
        dest = folder(*team)
        meta = json.loads((dest / "done.json").read_text())
        stream = schedule(env, seed)
        assert tuple(meta["team"]) == team and len(stream) * base.B[env] == meta["steps"]
        log = list(records(dest / "progress.jsonl"))
        assert [x["i"] for x in log] == list(range(5 if arm == "ours" else 1, len(stream) + 1))
        for x in log:
            if "mission" in x:
                row = stream[x["i"] - 1]
                assert (x["mission"], x["start"]) == (row["id"], row["seed"])
        assert len(curves[team]) == 64
        for i, j in marks(env).items():
            if j >= 65:
                ds = scored(env, base.K[env], arm, seed, j, "dev", starts)
                y = 100 * sum(d["delivered"] for d in ds.values()) / 256
                points.append(
                    {
                        "setting": env,
                        "arm": arm,
                        "seed": seed,
                        "index": j,
                        "steps": i * base.B[env],
                        "delivery": y,
                    }
                )
                curves[team].append(y)
            if j in (64, 80, 96):
                h = [x for x in log if x["i"] <= i]
                work.append(
                    {
                        "setting": env,
                        "arm": arm,
                        "seed": seed,
                        "budget": j // 4,
                        "scheduled": i * base.B[env],
                        "live": sum(x["live"] for x in h),
                        "updates": sum(x["updates"] for x in h),
                        "labels": sum(x.get("labels", 0) for x in h),
                        "seconds": h[-1]["seconds"],
                        "lr": meta["rate"] * train.LR[arm],
                    }
                )
            if j in q.ENDPOINTS:
                table.extend(endpoint(env, base.K[env], arm, seed, j, "original", starts))
    by = {
        (x["setting"], x["arm"], x["seed"], x["budget"]): x["delivery"]
        for x in table
        if x["split"] == "test" and x["group"] == "all"
    }
    for env, arms in ARMS.items():
        for arm in arms:
            shifts = {}
            for j in q.ENDPOINTS:
                shifts[f"dev{j // 4}"] = [
                    mean(c[j - 4 : j]) - mean(c[j - 8 : j - 4])
                    for c in [curves[env, arm, s] for s in q.SEEDS]
                ]
            shifts["test24-20"] = [by[env, arm, s, 24] - by[env, arm, s, 20] for s in q.SEEDS]
            checks = [dict(setting=env, arm=arm, contrast=k, **drift(x)) for k, x in shifts.items()]
            tests.extend(checks)
            verdict.append(
                dict(
                    setting=env,
                    arm=arm,
                    **{f"test{j}": mean(by[env, arm, s, j] for s in q.SEEDS) for j in (16, 20, 24)},
                    stable=all(x["status"] == "stable" for x in checks),
                )
            )
    for name, items in (
        ("curves", points),
        ("work", work),
        ("drift", tests),
        ("stability", verdict),
        ("endpoints", summaries(table)),
        ("extended_seeds", [r for r in table if r["budget"] > 16]),
    ):
        old.save(TABLES, name + ".csv", items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["transfer", "stability", "fresh"])
    a = p.parse_args()
    if a.only == "fresh":
        q.OUT = Path("results/extension_fresh")
        TABLES = q.OUT / "tables"
    TABLES.mkdir(exist_ok=True, parents=True)
    starts = {}
    if a.only != "stability":
        transfer(starts, a.only == "fresh")
    if a.only not in ("transfer", "fresh"):
        stability(starts)
    print("Validated", len(starts), "distinct sets of starts")
