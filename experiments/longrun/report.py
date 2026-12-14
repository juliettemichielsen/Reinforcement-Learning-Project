"""Audit checkpoints, matched starts, mission records, timing and seed-level contrasts."""

import hashlib
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.handoff import report as old
from experiments.handoff.common import missions
from experiments.longrun.base import MARKS, ROOT, B, H, K, folder
from experiments.longrun.score import MEM, OPP, PLAIN, PROBES, checkpoint, panel, teams

T = 2.7764451052
OUT = ROOT / "tables"


def interval(xs):
    assert len(xs) == 5
    m = st.mean(xs)
    half = T * st.stdev(xs) / 5**0.5
    return m, m - half, m + half


def save(file, rows):
    assert rows, file
    OUT.mkdir(parents=True, exist_ok=True)
    old.save(OUT, file + ".csv", rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open() as f:
        for ln in f:
            if ln.startswith("{"):
                yield json.loads(ln)


def progress():
    curves = []
    by = defaultdict(list)
    history = []
    starts = {}
    for name, arm, seed in teams():
        out = folder(name, arm, seed)
        assert (out / "DONE").exists(), out
        rows = panel(name)
        ref = Path("results/handoff/models") / name / arm / f"s{seed}.pt"
        points = []
        for j in range(1, 33):
            model = checkpoint(name, arm, seed, j)
            blob = torch.load(model, map_location="cpu", weights_only=True)
            sha = digest(model)
            steps = j * 25 * B[name] // 4 if arm in PLAIN else B[name] * MARKS[j - 1]
            assert (blob["env"], blob["arm"], blob["seed"], blob["index"], blob["steps"]) == (
                name,
                arm,
                seed,
                j,
                steps,
            )
            if j == 8 and ref.exists() and arm != "bc":
                prior = torch.load(ref, map_location="cpu", weights_only=True)
                assert prior["steps"] == steps
                delta = max(
                    (prior["weights"][k] - v).abs().max().item() for k, v in blob["weights"].items()
                )
                history.append(
                    {
                        "setting": name,
                        "arm": arm,
                        "seed": seed,
                        "max_abs_delta": delta,
                        "exact": int(delta == 0),
                    }
                )
            file = ROOT / "dev" / name / arm / f"s{seed}" / f"c{j:02d}.jsonl"
            data = list(records(file))
            assert [r["id"] for r in rows] == [d["id"] for d in data], file
            for d in data:
                assert (d["seed"], d["arm"], d["index"], d["episodes"], d["model"], d["split"]) == (
                    seed,
                    arm,
                    j,
                    32,
                    sha,
                    "dev",
                )
                assert d["initial"] == starts.setdefault(d["id"], d["initial"])
                assert 0 <= d["delivered"] <= 32
            value = 100 * sum(d["delivered"] for d in data) / 256
            points.append(value)
            curves.append(
                {
                    "setting": name,
                    "arm": arm,
                    "seed": seed,
                    "index": j,
                    "steps": steps,
                    "delivery": value,
                    "model": sha,
                }
            )
        by[name, arm].append(points)
    if history:
        save("prefix", history)
    save("curves", curves)
    deltas = []
    for (name, arm), vs in by.items():
        means = [st.mean(col) for col in zip(*vs)]
        diffs = [st.mean(v[-4:]) - st.mean(v[-8:-4]) for v in vs]
        shift, lo, hi = interval(diffs)
        late, ll, lh = interval([v[31] - v[15] for v in vs])
        status = (
            "stable"
            if lo > -2 and hi < 2
            else "rising"
            if lo > 0
            else "falling"
            if hi < 0
            else "inconclusive"
        )
        deltas.append(
            {
                "setting": name,
                "arm": arm,
                "m2": means[7],
                "m4": means[15],
                "m6": means[23],
                "m8": means[31],
                "shift_4to8": late,
                "lo_4to8": ll,
                "hi_4to8": lh,
                "previous": st.mean(means[-8:-4]),
                "last": st.mean(means[-4:]),
                "delta": shift,
                "low": lo,
                "high": hi,
                "status": status,
            }
        )
    save("stability", deltas)
    print(
        len(curves), "checkpoints,", sum(d["exact"] for d in history), "exact prefixes of", len(history)
    )


def auc(negative, positive):
    x = np.sort(negative)
    return float(
        np.mean((np.searchsorted(x, positive, "left") + np.searchsorted(x, positive, "right")) * 0.5)
        / len(x)
    )


def detect(arm, seed, rows, ds, twins):
    stats = []
    for t in PROBES:
        results = [[], []]
        for r in rows:
            if r["split"] != "test" or r["faults"] != OPP:
                continue
            h = twins[old.twinspec(r)]
            p = ds[r["id"]]
            assert set(p["triggers"][0]) == {0}
            assert p["initial"] == h["initial"]
            ok = np.ones((100, 8), dtype=bool)
            ok[np.arange(100), p["victim"][0]] = False
            for d in (h, p):
                f = np.asarray(d["finish"])
                ok[(f > 0) & (f <= t)] = False
            if not ok.any():
                continue
            for group, d in zip(results, (h, p)):
                a = np.asarray(d["probes"][str(t)])
                assert a.shape == (3, 100, 8)
                group.append(a[:, ok])
        (n, ng, nc), (p, pg, pc) = [np.concatenate(z, axis=1) for z in results]
        assert np.isfinite(n).all() and np.isfinite(p).all()
        stats.append(
            {
                "arm": arm,
                "seed": seed,
                "t": t,
                "paired_robots": len(n),
                "auc": auc(n, p),
                "fpr": float(np.mean(n >= 0.5)),
                "tpr": float(np.mean(p >= 0.5)),
                "healthy_gate": float(ng.mean()),
                "opp_gate": float(pg.mean()),
                "healthy_gain_if_close": float(ng[nc > 0].mean()),
                "opp_gain_if_close": float(pg[pc > 0].mean()),
            }
        )
    return stats


def validate(name, arm, seed, rows, hashes, *, file=None, model=None, index=32):
    file = file or ROOT / "scores" / name / arm / f"s{seed}"
    sha = digest(model or checkpoint(name, arm, seed, index))
    data = [rec for path in sorted(file.glob("p*.jsonl")) for rec in records(path)]
    assert len(data) == len(rows), (file, len(data))
    ds = {d["id"]: d for d in data}
    assert ds.keys() == {r["id"] for r in rows}
    for row in rows:
        d = ds[row["id"]]
        assert (d["split"], d["arm"], d["seed"], d["index"], d["model"]) == (
            row["split"],
            arm,
            seed,
            index,
            sha,
        )
        assert d["initial"] == hashes.setdefault((name, row["id"]), d["initial"])
        assert d["episodes"] == len(d["finish"]) == len(d["cross"]) == 100
        assert d["crossed"] == sum(c > 0 for c in d["cross"])
        assert d["delivered"] == sum(t > 0 for t in d["finish"])
        assert all(
            0 <= t <= H[name] and 0 <= c <= (t or H[name]) for t, c in zip(d["finish"], d["cross"])
        )
        assert len(d["triggers"]) == len(d["victim"]) == 1 + row["faults"].count(";")
        if row["faults"] == "healthy":
            assert set(d["triggers"][0]) == {-1}
        for trig, ids in zip(d["triggers"], d["victim"]):
            assert len(trig) == len(ids) == 100
            assert all(
                -1 <= t < (end or H[name]) and (t < 0 or 0 <= who < K[name])
                for t, who, end in zip(trig, ids, d["finish"])
            )
    return ds


def endpoints():
    hashes = {}
    cases = []
    detection = []
    per = []
    count = 0
    for name in K:
        rows = missions(name, ["test", "heldout"])
        fixed = [(a, -1) for a in old.FIXED[name]]
        jobs = [(arm, seed) for n, arm, seed in teams() if n == name]
        if name == "doorway":
            jobs += [("strong", -1)] + [("reset", seed) for seed in range(5)]
        for arm, seed in fixed + jobs:
            if (arm, seed) in fixed:
                ds = old.load_team(name, arm, seed, rows, hashes)
            else:
                ds = validate(name, arm, seed, rows, hashes)
                count += len(ds) * 100
            twins = {old.twinspec(r): ds[r["id"]] for r in rows if r["faults"] == "healthy"}
            if arm in MEM:
                detection.extend(detect(arm, seed, rows, ds, twins))
            groups = defaultdict(list)
            for row in rows:
                item = old.summarize(row, ds[row["id"]], twins[old.twinspec(row)])
                cases.append(item)
                for g in old.groups(name, row):
                    groups[row["split"], g].append(item)
            for (split, group), items in groups.items():
                per.append(
                    dict(
                        setting=name,
                        split=split,
                        group=group,
                        arm=arm,
                        seed=seed,
                        **old.aggregate(items),
                    )
                )
    save("missions", cases)
    save("seeds", per)
    save("detection", detection)
    tab = defaultdict(dict)
    for r in per:
        tab[r["setting"], r["split"], r["group"], r["arm"]][r["seed"]] = r
    avgs = []
    contrasts = []
    for (name, split, group, arm), v in sorted(tab.items()):
        tag = {"setting": name, "split": split, "group": group, "arm": arm}
        seedkeys = sorted(v)
        assert seedkeys in ([-1], list(range(5)))
        metrics = {}
        for key in next(iter(v.values())):
            if key in (*tag, "seed"):
                continue
            xs = [a[key] for a in v.values() if a[key] is not None]
            metrics[key] = st.mean(xs) if xs else None
        avgs.append(dict(**tag, seeds=len(v), **metrics))
        for other in (
            "plain",
            "plain4",
            "plain_z",
            "script",
            "teacher",
            "dagger",
            "near",
            "track",
            "contact",
            "strong",
            "gru",
            "reset",
            "memoryless",
            "clone",
            "bc",
        ):
            comp = tab.get((name, split, group, other))
            if not comp or other == arm:
                continue
            both = len(v) == len(comp) == 1
            diff = [
                v.get(i, v.get(-1))["delivery"] - comp.get(i, comp.get(-1))["delivery"]
                for i in range(5)
            ]
            m, lo, hi = (diff[0], None, None) if both else interval(diff)
            contrasts.append(dict(**tag, against=other, delta=m, low=lo, high=hi))
    save("summary", avgs)
    save("contrasts", contrasts)
    print(count, "new endpoint episodes validated")


def timing():
    costs = []
    kernels = []
    work = []
    for name, arm, seed in teams():
        file = ROOT / "logs" / f"{name}_{arm}_s{seed}.log"
        if arm in PLAIN:
            d = {r["i"]: r for r in records(file)}
            assert set(d) == set(range(1, 801))
            for j in (200, 400, 600, 800):
                subset = [d[i] for i in range(1, j + 1)]
                roll = sum(r["rollout"] for r in subset)
                opt = sum(r["update"] for r in subset)
                count = sum(r["count"] for r in subset)
                zero = sum(r["count"] == 0 for r in subset)
                costs.append(
                    {
                        "setting": name,
                        "arm": arm,
                        "seed": seed,
                        "rounds": j,
                        "steps": j * B[name] // 4,
                        "seconds": roll + opt,
                        "rollout": roll,
                        "optimize": opt,
                        "updates": count,
                        "zero_rounds": zero,
                        "updates_per_round": count / j,
                        "steps_s": j * B[name] / 4 / (roll + opt),
                    }
                )
            work.append(
                {
                    "setting": name,
                    "arm": arm,
                    "seed": seed,
                    "rounds": j,
                    "actor_updates": count,
                    "imitation_updates": 0,
                    "no_actor_step": zero,
                    "final_100_actor_updates": sum(r["count"] for r in subset[-100:]),
                }
            )
        else:
            lines = [r.split() for r in file.read_text().splitlines() if r and r[0].isdigit()]
            d = {int(r[0]): int(r[5]) for r in lines}
            demo = arm in ("ours", "adaptive", "contact")
            assert set(d) == set(range(6 if demo else 1, 201)), file
            sup = arm in ("clone", "bc", "dagger", "distill")
            work.append(
                {
                    "setting": name,
                    "arm": arm,
                    "seed": seed,
                    "rounds": len(d),
                    "actor_updates": 0 if sup else sum(d.values()),
                    "imitation_updates": (sum(d.values()) if sup else 1000 if demo else 0),
                    "no_actor_step": sum(not c for c in d.values()) if not sup else None,
                    "final_100_actor_updates": None if sup else sum(d[i] for i in range(101, 201)),
                }
            )
    for name in K:
        log = ROOT / "logs" / f"bench_{name}.log"
        assert "gradient parity PASS" in log.read_text()
        assert f"PASS {name} " in (ROOT / "logs" / "plain.log").read_text()
        bench = list(records(log))
        assert len(bench) == 4
        times = {
            k: st.mean(r[k] for r in bench)
            for k in ("reference_collect", "fast_collect", "reference_update", "fast_update")
        }
        for arm in PLAIN:
            rows = [r for r in costs if r["setting"] == name and r["rounds"] == 800 and r["arm"] == arm]
            n = st.mean(r["updates_per_round"] for r in rows)
            ref = times["reference_collect"] + times["reference_update"] * n
            fast = times["fast_collect"] + times["fast_update"] * n
            kernels.append(
                dict(
                    setting=name,
                    arm=arm,
                    **times,
                    collection_ratio=times["reference_collect"] / times["fast_collect"],
                    equal_update_estimate=ref / fast,
                    updates_per_round=n,
                    wall_seconds=st.mean(r["seconds"] for r in rows),
                    zero_rounds=st.mean(r["zero_rounds"] for r in rows),
                )
            )
    fixed = []
    for name in K:
        pairs = list(records(ROOT / "logs" / f"equal_{name}.log"))
        assert len(pairs) == 6
        for epochs in (4, 20):
            count = epochs * (B[name] // 4000)

            def total(r, mode, n):
                return r[mode + "_collect"] + r[mode + "_sgd" + str(n)]

            ref = st.mean(total(r, "reference", count) for r in pairs)
            fast = st.mean(total(r, "fast", count) for r in pairs)
            c = st.mean(r["reference_collect"] for r in pairs)
            d = st.mean(r["fast_collect"] for r in pairs)
            fixed.append(
                {
                    "setting": name,
                    "cap": epochs,
                    "minibatches": count,
                    "pairs": len(pairs),
                    "reference_collect": c,
                    "fast_collect": d,
                    "collector_speedup": c / d,
                    "reference_sgd": ref - c,
                    "fast_sgd": fast - d,
                    "reference_total": ref,
                    "fast_total": fast,
                    "same_work_speedup": ref / fast,
                    "faster_pairs": sum(
                        total(r, "reference", count) > total(r, "fast", count) for r in pairs
                    ),
                }
            )
    save("equal_work", fixed)
    save("timing", costs)
    save("speed", kernels)
    save("updates", work)


if __name__ == "__main__":
    torch.set_num_threads(1)
    progress()
    timing()
    endpoints()
