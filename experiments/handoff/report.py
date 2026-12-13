"""Validate raw scored missions, aggregate within seed, and pair against baselines."""

import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

from experiments.handoff.common import ROOT, SIZE, missions
from experiments.handoff.evaluate import checkpoint

TRAINED = ("plain", "dagger", "residual", "mapush", "bc", "ours", "adaptive")
EXTRA = ("contact", "distill")
FIXED = {"doorway": ("teacher", "script", "route", "track", "near"), "corner": ("teacher", "script")}
BUDGET = {"doorway": 1980000, "corner": 2000000}


def twinspec(r):
    return (r["geometry"], r["noise"], r["seed"])


def groups(name, r):
    f = r["faults"]
    result = ["all"]
    if f == "healthy":
        result.append("healthy")
    else:
        result += ["faulted", "schedule " + f]
        if ";" in f:
            result.append("two")
        elif "step:0" in f:
            if f.startswith("adversarial"):
                result.append("opposing start")
            else:
                result.append("early")
                result.append("start " + f.split("|")[0])
        else:
            result.append("event single")
    result.append("noisy" if "a0.10" in r["id"] else "clean")
    result.append("layout " + str(r["seed"]))
    key = (
        r["geometry"].split(";")[0]
        if name == "doorway"
        else ("long" if "length=0.50" in r["geometry"] else "short")
    )
    result.append(key)
    if "healthy" in result or "early" in result:
        result.append(key + (" healthy" if f == "healthy" else " early"))
    return result


def pct(a, b):
    return a * 100 / b if b else None


def load_team(name, arm, seed, rows, hashes):
    folder = ROOT / "scores" / name / arm / f"s{seed}"
    paths = {f.stem: f for f in folder.glob("*.json")}
    expected = {r["id"] for r in rows}
    if paths.keys() != expected:
        raise ValueError(
            f"{folder}: {len(expected - paths.keys())} missing, {len(paths.keys() - expected)} extra"
        )
    path = checkpoint(name, arm, seed)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if arm in (*TRAINED, *EXTRA) and arm != "plain":
        import torch

        m = torch.load(path, weights_only=True, map_location="cpu")
        assert (m["env"], m["arm"], m["seed"], m["steps"]) == (
            name,
            arm,
            seed,
            BUDGET[name] // (10 if arm == "bc" else 1),
        )
    if arm == "plain":
        with open(path.with_name("log.csv")) as log:
            rounds = list(csv.reader(log))[1:]
        assert len(rounds) == 200 and int(rounds[-1][1]) == BUDGET[name]
    data = {}
    deadline = 300 if name == "doorway" else 500
    for row in rows:
        key = row["id"]
        d = json.loads(paths[key].read_text())
        assert (d["id"], d["split"], d["arm"], d["seed"], d["model"]) == (
            key,
            row["split"],
            arm,
            seed,
            sha,
        ), key
        assert d["initial"] == hashes.setdefault((name, key), d["initial"]), key
        assert d["episodes"] == len(d["finish"]) == len(d["cross"]) == 100
        assert d["crossed"] == sum(c > 0 for c in d["cross"])
        assert d["delivered"] == sum(t > 0 for t in d["finish"])
        assert all(
            0 <= t <= deadline and 0 <= c <= (t or deadline) for t, c in zip(d["finish"], d["cross"])
        )
        assert len(d["triggers"]) == 1 + row["faults"].count(";")
        if row["faults"] == "healthy":
            assert set(d["triggers"][0]) == {-1}
        assert all(
            len(f) == 100 and all(-1 <= t < (end or deadline) for t, end in zip(f, d["finish"]))
            for f in d["triggers"]
        )
        assert all(
            t < 0 or 0 <= who < SIZE[name]
            for f, ids in zip(d["triggers"], d["victim"])
            for t, who in zip(f, ids)
        )
        data[key] = d
    return data


def summarize(row, d, twin):
    assert twin["initial"] == d["initial"]
    n = d["episodes"]
    steps = d["finish"]
    hit = d["delivered"]
    reaches = d["crossed"]
    both = sum(bool(t and c) for t, c in zip(steps, d["cross"]))
    indices = [i for i, when in enumerate(zip(*d["triggers"])) if min(when) >= 0]
    lost = sum(twin["finish"][i] > 0 and not steps[i] for i in indices)
    helped = sum(steps[i] > 0 and not twin["finish"][i] for i in indices)
    nt = len(indices)
    return {
        "id": row["id"],
        "setting": row["env"],
        "split": row["split"],
        "arm": d["arm"],
        "seed": d["seed"],
        "model": d["model"],
        "initial": d["initial"],
        "episodes": n,
        "geometry": row["geometry"],
        "faults": row["faults"],
        "noise": row["noise"],
        "layout": row["seed"],
        "delivered": hit,
        "entry": reaches,
        "entered_and_delivered": both,
        "no_entry_fail": n - reaches - hit + both,
        "after_entry_fail": reaches - both,
        "sum_steps": sum(steps),
        "started": nt,
        "healthy_started": sum(twin["finish"][i] > 0 for i in indices),
        "delivered_started": sum(steps[i] > 0 for i in indices),
        "lost": lost,
        "rescued": helped,
        "cost_pp": pct(lost - helped, nt),
    }


def aggregate(v):
    def total(k):
        return sum(x[k] for x in v)

    n = total("episodes")
    matches = [r for r in v if r["cost_pp"] is not None]
    eligible = sum(r["episodes"] for r in v if r["faults"] != "healthy")
    return {
        "rows": len(v),
        "episodes": n,
        "delivery": pct(total("delivered"), n),
        "entry": pct(total("entry"), n),
        "after_entry_delivery": pct(total("entered_and_delivered"), total("entry")),
        "no_entry_fail": pct(total("no_entry_fail"), n),
        "after_entry_fail": pct(total("after_entry_fail"), n),
        "success_steps": total("sum_steps") / total("delivered") if total("delivered") else None,
        "defined_cost_rows": len(matches),
        "trigger_coverage": pct(total("started"), eligible),
        "cost_pp": stats.mean(r["cost_pp"] for r in matches) if matches else None,
        "pooled_cost_pp": pct(total("lost") - total("rescued"), total("started")),
    }


def save(out, filename, rows):
    with open(out / filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})


def compare(summary):
    averages = []
    differences = []
    for (name, split, group, arm), versions in sorted(summary.items()):
        row = {"setting": name, "split": split, "group": group, "arm": arm, "seeds": len(versions)}
        for metric in next(iter(versions.values())):
            vals = [metrics[metric] for metrics in versions.values() if metrics[metric] is not None]
            row[metric] = stats.mean(vals) if vals else None
        averages.append(row)
        if arm not in (
            "dagger",
            "residual",
            "ours",
            "adaptive",
            "teacher",
            "track",
            "contact",
            "near",
            "distill",
        ) or group.startswith("schedule "):
            continue
        for ref in (*TRAINED, *(EXTRA if name == "doorway" else ()), *FIXED[name]):
            refs = summary.get((name, split, group, ref))
            if ref == arm or not refs:
                continue
            for metric in ("delivery", "cost_pp", "entry", "no_entry_fail", "after_entry_fail"):
                ds = []
                for seed in range(5):
                    x = versions.get(seed, versions.get(-1))
                    y = refs.get(seed, refs.get(-1))
                    if x and y and x[metric] is not None and y[metric] is not None:
                        ds.append(x[metric] - y[metric])
                if not ds:
                    continue
                if -1 in versions and -1 in refs:
                    ds = ds[:1]
                avg = stats.mean(ds)
                radius = 2.776445105 * stats.stdev(ds) / math.sqrt(5) if len(ds) == 5 else None
                differences.append(
                    {
                        "setting": name,
                        "split": split,
                        "group": group,
                        "arm": arm,
                        "reference": ref,
                        "metric": metric,
                        "delta_pp": avg,
                        "lo95": avg - radius if radius is not None else None,
                        "hi95": avg + radius if radius is not None else None,
                        "seed_delta": " ".join(f"{x:.3f}" for x in ds),
                    }
                )
    return averages, differences


def paired_outcomes(name, rows, data):
    output = []
    for arm in (
        "dagger",
        "ours",
        "adaptive",
        "contact",
        "near",
        "distill",
        "track" if name == "doorway" else "teacher",
    ):
        for ref in (
            "plain",
            "script",
            "teacher",
            "track",
            "near",
            "adaptive",
            "contact",
            "distill",
            "ours",
            "mapush",
            "dagger",
            "residual",
            "bc",
        ):
            if ref == arm:
                continue
            for seed in range(5):
                left = data.get((arm, seed), data.get((arm, -1)))
                right = data.get((ref, seed), data.get((ref, -1)))
                if not left or not right:
                    continue
                if seed and (ref, -1) in data and (arm, -1) in data:
                    continue
                bygroup = defaultdict(list)
                for r in rows:
                    a, b = left[r["id"]], right[r["id"]]
                    win = sum(x and not y for x, y in zip(a["finish"], b["finish"]))
                    loss = sum(y and not x for x, y in zip(a["finish"], b["finish"]))
                    assert win - loss == a["delivered"] - b["delivered"]
                    for group in groups(name, r):
                        bygroup[r["split"], group].append((win, loss))
                for (split, group), values in sorted(bygroup.items()):
                    wins, losses = map(sum, zip(*values))
                    output.append(
                        {
                            "setting": name,
                            "split": split,
                            "group": group,
                            "arm": arm,
                            "reference": ref,
                            "seed": seed,
                            "episodes": 100 * len(values),
                            "wins": wins,
                            "losses": losses,
                            "delta_pp": (wins - losses) / len(values),
                        }
                    )
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--partial",
        action="store_true",
        help="validate only complete checkpoints, separate output folder",
    )
    args = p.parse_args()
    out = ROOT / ("interim" if args.partial else "tables")
    out.mkdir(exist_ok=True, parents=True)
    raw = []
    byseed = []
    pairs = []
    archive = []
    hashes = {}
    summary = defaultdict(dict)
    for name in SIZE:
        rows = missions(name, ["test", "heldout"])
        twins = {twinspec(r): r["id"] for r in rows if r["faults"] == "healthy"}
        data = {}
        for arm in (*TRAINED, *(EXTRA if name == "doorway" else ()), *FIXED[name]):
            for seed in range(5) if arm in (*TRAINED, *EXTRA) else [-1]:
                if args.partial and len(
                    list((ROOT / "scores" / name / arm / f"s{seed}").glob("*.json"))
                ) < len(rows):
                    continue
                d = load_team(name, arm, seed, rows, hashes)
                data[arm, seed] = d
                bygroup = defaultdict(list)
                for r in rows:
                    a = summarize(r, d[r["id"]], d[twins[twinspec(r)]])
                    raw.append(a)
                    for group in groups(name, r):
                        bygroup[r["split"], group].append(a)
                for (split, group), v in sorted(bygroup.items()):
                    agg = aggregate(v)
                    summary[name, split, group, arm][seed] = agg
                    byseed.append(
                        dict(setting=name, split=split, group=group, arm=arm, seed=seed, **agg)
                    )
                if arm == "plain" and seed < 3:
                    orig = Path(
                        f"results/methods/k_{name}_r{SIZE[name]}_plain_s{seed}_test/summary.csv"
                    )
                    with open(orig) as old:
                        for r in csv.DictReader(old):
                            diff = d[r["id"]]["delivered"] - round(float(r["delivered"]) * 100)
                            archive.append(
                                {"setting": name, "seed": seed, "id": r["id"], "difference": diff}
                            )
        pairs.extend(paired_outcomes(name, rows, data))
    averages, differences = compare(summary)
    for filename, records in [
        ("missions.csv", raw),
        ("seeds.csv", byseed),
        ("summary.csv", averages),
        ("deltas.csv", differences),
        ("pairs.csv", pairs),
        ("archive_check.csv", archive),
    ]:
        if records:
            save(out, filename, records)
    print(
        "missions",
        len(raw),
        "episodes",
        sum(x["episodes"] for x in raw),
        "unique starts by row",
        len(hashes),
    )
    print("archive", len(archive), "differences", sum(x["difference"] != 0 for x in archive))
    for x in averages:
        if x["group"] == "all":
            print(
                x["setting"],
                x["split"],
                x["arm"],
                x["seeds"],
                *[round(x[k], 2) for k in ["delivery", "entry", "cost_pp"]],
            )


if __name__ == "__main__":
    main()
