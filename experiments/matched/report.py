"""Recompute the matched study from raw evaluations and verify the budgets and starts."""

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

import torch

from experiments.handoff import report as old
from experiments.handoff.common import missions
from experiments.longrun import report as prior
from experiments.longrun.score import panel
from experiments.matched.run import ENDPOINTS, teams
from experiments.matched.train import (
    ARMS,
    CLONES,
    LR,
    RATES,
    ROOT,
    TUNE,
    base,
    folder,
    marks,
    schedule,
    selection,
)

OUT = ROOT / "tables"


def save(name, rows):
    assert rows, name
    old.save(OUT, name + ".csv", rows)


def drift(changes):
    delta, lo, hi = prior.interval(changes)
    status = (
        "stable"
        if lo >= -2 and hi <= 2
        else "rising"
        if lo > 0
        else "falling"
        if hi < 0
        else "inconclusive"
    )
    return {"delta": delta, "low": lo, "high": hi, "status": status}


def audit_search():
    table = []
    rates = {}
    starts = {}
    for name, arms in ARMS.items():
        rows = selection(name)
        assert all(r["split"] == "dev" for r in rows)
        assert not {r["id"] for r in rows}.intersection(r["id"] for r in panel(name))
        for arm in arms:
            choice = json.loads((ROOT / "chosen" / name / f"{arm}.json").read_text())
            scores = []
            for trial, rate in enumerate(RATES):
                pair = []
                for seed in TUNE:
                    d = json.loads((folder(name, arm, seed, trial) / "done.json").read_text())
                    assert (d["name"], d["arm"], d["seed"], d["trial"], d["rate"], d["steps"]) == (
                        name,
                        arm,
                        seed,
                        trial,
                        rate,
                        25 * base.B[name],
                    )
                    assert len(d["dev"]) == len(rows) == 24
                    for r, v in zip(rows, d["dev"], strict=True):
                        assert (v["id"], v["seed"], v["arm"], v["split"], v["episodes"]) == (
                            r["id"],
                            seed,
                            arm,
                            "dev",
                            32,
                        )
                        assert v["initial"] == starts.setdefault(r["id"], v["initial"])
                    assert sum(x["delivered"] for x in d["dev"]) == d["total"]
                    pair.append(d["total"])
                scores.append(pair)
                denom = len(rows) * 32
                table.append(
                    {
                        "setting": name,
                        "arm": arm,
                        "factor": rate,
                        "lr": LR[arm] * rate,
                        "seed100": 100 * pair[0] / denom,
                        "seed101": 100 * pair[1] / denom,
                        "mean": 100 * mean(pair) / denom,
                        "selected": int(rate == choice["rate"]),
                    }
                )
            assert scores == choice["totals"]
            assert RATES[max(range(len(scores)), key=lambda i: sum(scores[i]))] == choice["rate"]
            rates[name, arm] = choice["rate"]
    save("search", table)
    return rates


def audit_fits(rates):
    curves = []
    work = []
    by = defaultdict(list)
    starts = {}
    for name, arm, seed in teams():
        path = folder(name, arm, seed)
        rate = rates[name, CLONES.get(arm, arm)]
        done = json.loads((path / "done.json").read_text())
        assert (done["name"], done["arm"], done["seed"], done["rate"], done["steps"]) == (
            name,
            arm,
            seed,
            rate,
            max(marks(name)) * base.B[name],
        )
        rows = schedule(name, seed)
        history = list(prior.records(path / "progress.jsonl"))
        assert [x["i"] for x in history] == list(range(5 if arm == "ours" else 1, len(rows) + 1))
        for x in history:
            row = rows[x["i"] - 1]
            if x.get("demos") is None:
                assert (x["mission"], x["start"]) == (row["id"], row["seed"])
            assert 0 < x["live"] <= base.B[name] * x.get("demos", 1)
        panel_ids = [r["id"] for r in panel(name)]
        points = []
        for i, j in marks(name).items():
            file = path / f"c{j:02}.pt"
            blob = torch.load(file, weights_only=True, map_location="cpu")
            assert (
                blob["env"],
                blob["arm"],
                blob["seed"],
                blob["rate"],
                blob["steps"],
                blob["index"],
            ) == (name, arm, seed, rate, i * base.B[name], j)
            assert all(torch.isfinite(x).all() for x in blob["weights"].values())
            if j in ENDPOINTS:
                h = [x for x in history if x["i"] <= i]
                work.append(
                    {
                        "setting": name,
                        "arm": arm,
                        "seed": seed,
                        "budget": j // 4,
                        "lr": LR[CLONES.get(arm, arm)] * rate,
                        "scheduled": blob["steps"],
                        "live": sum(x["live"] for x in h),
                        "updates": sum(x["updates"] for x in h),
                        "labels": sum(x.get("labels", 0) for x in h),
                        "plain_zero": sum(x.get("zero", 0) for x in h),
                        "fallback": sum(x.get("fallback", 0) for x in h),
                    }
                )
            if arm in CLONES:
                continue
            sha = prior.digest(file)
            ds = list(prior.records(ROOT / "dev" / name / arm / f"s{seed}" / f"c{j:02}.jsonl"))
            assert [x["id"] for x in ds] == panel_ids
            for x in ds:
                assert (x["seed"], x["arm"], x["index"], x["model"], x["episodes"], x["split"]) == (
                    seed,
                    arm,
                    j,
                    sha,
                    32,
                    "dev",
                )
                assert x["initial"] == starts.setdefault(x["id"], x["initial"])
                assert 0 <= x["delivered"] <= 32
            value = sum(x["delivered"] for x in ds) * 100 / 256
            points.append(value)
            curves.append(
                {
                    "setting": name,
                    "arm": arm,
                    "seed": seed,
                    "index": j,
                    "steps": blob["steps"],
                    "delivery": value,
                }
            )
        if points:
            by[name, arm].append(points)
    late = []
    for (name, arm), series in by.items():
        for j in ENDPOINTS:
            changes = [mean(s[j - 4 : j]) - mean(s[j - 8 : j - 4]) for s in series]
            late.append(
                {
                    "setting": name,
                    "arm": arm,
                    "budget": j // 4,
                    "earlier": mean(mean(s[j - 8 : j - 4]) for s in series),
                    "later": mean(mean(s[j - 4 : j]) for s in series),
                    **drift(changes),
                }
            )
    save("curves", curves)
    save("updates", work)
    save("stability", late)
    return {(x["setting"], x["arm"], x["budget"]): x["status"] for x in late}


def endpoints():
    hashes = {}
    with (OUT / "paths.csv").open() as f:
        # Two widths can have identical starting positions and different walls.
        paths = {
            (r["setting"], r["geometry"], r["layout"], r["initial"]): r["paths"].split()
            for r in csv.DictReader(f)
        }
    strata = defaultdict(Counter)
    per = []
    detectors = []
    for name in ARMS:
        rows = missions(name, ["test", "heldout"])
        fixed = list(old.FIXED[name]) + (["strong"] if name == "doorway" else [])
        jobs = [(a, -1, 0) for a in fixed] + [
            (a, s, j)
            for n, a, s in teams()
            if n == name
            for j in ENDPOINTS
            if j == 64 or a not in CLONES
        ]
        for arm, seed, j in jobs:
            if arm == "strong":
                ds = prior.validate(name, arm, seed, rows, hashes)
            elif arm in fixed:
                ds = old.load_team(name, arm, seed, rows, hashes)
            else:
                ds = prior.validate(
                    name,
                    arm,
                    seed,
                    rows,
                    hashes,
                    file=ROOT / "scores" / name / arm / f"s{seed}" / f"c{j:02}",
                    model=folder(name, arm, seed) / f"c{j:02}.pt",
                    index=j,
                )
            twins = {old.twinspec(r): ds[r["id"]] for r in rows if r["faults"] == "healthy"}
            if arm == "gru":
                detectors.extend(
                    {"budget": j // 4, **values} for values in prior.detect(arm, seed, rows, ds, twins)
                )
            groups = defaultdict(list)
            for row in rows:
                d = ds[row["id"]]
                item = old.summarize(row, d, twins[old.twinspec(row)])
                assert item["delivered"] + item["no_entry_fail"] + item["after_entry_fail"] == 100
                for g in old.groups(name, row):
                    groups[row["split"], g].append(item)
                if row["split"] == "test" and j in (0, 64):
                    key = name, row["geometry"], str(row["seed"]), d["initial"]
                    for kind, c, t in zip(paths[key], d["cross"], d["finish"], strict=True):
                        counts = strata[name, arm, seed, kind]
                        counts["episodes"] += 1
                        counts["entry"] += int(c > 0)
                        counts["hit"] += int(t > 0)
            for (split, group), items in groups.items():
                per.append(
                    {
                        "setting": name,
                        "split": split,
                        "group": group,
                        "arm": arm,
                        "seed": seed,
                        "budget": j // 4,
                        **old.aggregate(items),
                    }
                )
    save(
        "planner",
        [
            {
                "setting": n,
                "arm": a,
                "seed": s,
                "path": kind,
                "episodes": v["episodes"],
                "entry": 100 * v["entry"] / v["episodes"],
                "delivery": 100 * v["hit"] / v["episodes"],
            }
            for (n, a, s, kind), v in strata.items()
        ],
    )
    save("detection", detectors)
    save("seeds", per)
    return per


def summarize(per, late):
    values = defaultdict(dict)
    for row in per:
        key = tuple(row[k] for k in ("setting", "split", "group", "arm", "budget"))
        values[key][row["seed"]] = row
    means = []
    contrasts = []
    changes = []
    groups = defaultdict(dict)
    for (name, split, group, arm, budget), scores in sorted(values.items()):
        assert set(scores) == (set(range(5)) if budget else {-1})
        key = {"setting": name, "split": split, "group": group}
        deliveries = [s["delivery"] for _, s in sorted(scores.items())]
        point, lo, hi = prior.interval(deliveries) if budget else (deliveries[0], None, None)
        means.append(
            {
                **key,
                "arm": arm,
                "budget": budget,
                "seeds": len(scores),
                "delivery": point,
                "low": lo,
                "high": hi,
                **{
                    k: mean(v[k] for v in scores.values())
                    for k in ("entry", "no_entry_fail", "after_entry_fail")
                },
            }
        )
        for j in [budget] if budget else [12, 16]:
            groups[name, split, group, j][arm] = deliveries if budget else deliveries * 5
        if budget == 16 and arm not in CLONES:
            before = values[name, split, group, arm, 12]
            shift = drift([deliveries[i] - before[i]["delivery"] for i in range(5)])
            changes.append(
                {
                    **key,
                    "arm": arm,
                    "at12": mean(v["delivery"] for v in before.values()),
                    "at16": point,
                    **shift,
                    "window12": late[name, arm, 12],
                    "window16": late[name, arm, 16],
                    "plateau": int(
                        shift["status"] == late[name, arm, 12] == late[name, arm, 16] == "stable"
                    ),
                }
            )
    for (name, split, group, budget), methods in sorted(groups.items()):
        if group not in ("all", "healthy", "opposing start", "faulted", "long", "short", "two"):
            continue
        for a, b in combinations(sorted(methods), 2):
            if a not in ARMS[name] and b not in ARMS[name]:
                continue
            d, lo, hi = prior.interval([x - y for x, y in zip(methods[a], methods[b], strict=True)])
            contrasts.append(
                {
                    "setting": name,
                    "split": split,
                    "group": group,
                    "budget": budget,
                    "first": a,
                    "second": b,
                    "first_minus_second": d,
                    "low": lo,
                    "high": hi,
                }
            )
    save("summary", means)
    save("change", changes)
    save("contrasts", contrasts)


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    rates = audit_search()
    print("Verified all tuning trials", flush=True)
    late = audit_fits(rates)
    print("Verified all fits and development panels", flush=True)
    summarize(endpoints(), late)
    print("Verified both endpoints and common starts")
