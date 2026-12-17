"""Analyze common-prefix recovery. The uncertainty unit is the independent reset seed."""

import numpy as np
import torch

from experiments.after_fault.benchmark import OUT
from experiments.after_fault.forks import ARMS, CHECK, CONDITIONS, SIZES, N
from experiments.after_fault.learn import read, restore, utility
from experiments.handoff.report import save

ROOTS = SIZES["eval"]
SHAM = tuple("sham_" + a for a in ARMS[3:])


def stack(fault, arm):
    rows = [read("eval", i, fault, arm) for i in range(ROOTS)]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def active(d):
    return (d["finish"] == 0) | (d["finish"] > CHECK)


def validate(data):
    control = data["healthy", "near"]
    assert len(set(control["initial"])) == ROOTS
    for (f, a), v in data.items():
        ref = data[f, "near"]
        for k in ("pre", "initial", "onset"):
            assert np.array_equal(v[k], control[k]), (f, a, k)
        for k in ("victim", "snapshot"):
            assert np.array_equal(v[k], ref[k]), (f, a, k)
        assert np.array_equal(v["trajectory"][..., 0], ref["trajectory"][..., 0])
        assert np.array_equal(active(v), active(ref))
        assert np.array_equal(v["finish"][~active(ref)], ref["finish"][~active(ref)])
        if a.startswith("sham_"):
            assert np.array_equal(
                v["selected"], data["healthy", a.removeprefix("sham_")]["selected"]
            )
        if f != "healthy":
            fired = (v["finish"] == 0) | (v["finish"] > v["onset"][:, None])
            assert np.array_equal(fired, v["victim"] >= 0)
        assert (v["postwall"] >= 0).all() and (v["postdrive"] >= 0).all()


def catchup(v, control):
    # The first entry is the decision state. Require 10 *subsequent* consecutive frames.
    gap = v["trajectory"][..., 1:] - control["trajectory"][..., 1:]
    run = np.lib.stride_tricks.sliding_window_view(gap <= 0.015, 10, axis=-1).all(-1).any(-1)
    return run | ((v["finish"] > 0) & (v["finish"] <= 170))


def outcomes(v, control):
    success = v["finish"] > 0
    available = (np.arange(8) != v["victim"][..., None]) & active(v)[..., None]
    return {
        "delivery": success * 100.0,
        "catchup": catchup(v, control) * 100.0,
        "steps": np.where(success, v["finish"], 300),
        "wall": v["postwall"],
        "drive": v["postdrive"],
        "utility": utility(v),
        "permission": 100 * (v["selected"] & available).sum(-1) / available.sum(-1).clip(min=1),
        "used": 100 * v["activation"].sum(-1) / available.sum(-1).clip(min=1),
    }


def bootstrap(v, eligible, draws):
    counts = eligible.sum(1)
    sums = (v * eligible).sum(1, dtype=float)
    denom = counts[draws].sum(1)
    boots = sums[draws].sum(1)[denom > 0] / denom[denom > 0]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(counts.sum()),
        "difference": round(sums.sum() / counts.sum(), 6),
        "low": round(lo, 6),
        "high": round(hi, 6),
    }


def auc(pos, neg):
    a = np.sort(neg)
    return (np.searchsorted(a, pos, "left") + np.searchsorted(a, pos, "right")).mean() / (
        2 * len(a)
    )


def main():
    torch.set_num_threads(1)
    draws = np.random.default_rng(941).integers(ROOTS, size=(10000, ROOTS))
    data = {(f, a): stack(f, a) for f in CONDITIONS for a in ARMS}
    data.update({("adversarial", a): stack("adversarial", a) for a in SHAM})
    validate(data)
    clean = data["healthy", "near"]
    result = {key: outcomes(v, clean) for key, v in data.items()}
    summary, effects, diagnostics, transitions = [], [], [], []
    for f in CONDITIONS:
        base = data[f, "near"]
        both = active(base) & active(clean)
        eligible = np.ones((ROOTS, N), bool)
        fired = eligible if f == "healthy" else base["victim"] >= 0
        stall = base["trajectory"][..., 0] - clean["trajectory"][..., 0]
        groups = {"scheduled": eligible, "started": fired, "both_active": both}
        if f != "healthy":
            for size in (0.015, 0.03, 0.06):
                groups[f"gap{size}"] = both & (stall >= size)
            for o in (55, 85):
                groups[f"onset{o}"] = fired & (base["onset"][:, None] == o)
            for g in ("clean", "noisy"):
                groups[g] = fired & (((np.arange(ROOTS) // 3) % 2 == int(g == "noisy"))[:, None])
        for group, m in groups.items():
            assert m.any()
            arms = (
                ARMS + SHAM
                if f == "adversarial" and (group == "both_active" or group.startswith("gap"))
                else ARMS
            )
            for a in arms:
                row = result[f, a]
                values = {k: round(float(arr[m].mean()), 6) for k, arr in row.items()}
                if not group.startswith("gap"):
                    values["catchup"] = None
                if group != "both_active" and not group.startswith("gap"):
                    values["permission"] = values["used"] = None
                baseline = result["healthy", a.removeprefix("sham_")]
                summary.append(
                    {
                        "condition": f,
                        "population": group,
                        "arm": a,
                        "n": int(m.sum()),
                        **values,
                        "paired_loss": round((baseline["delivery"] - row["delivery"])[m].mean(), 6),
                        "paired_delay": round((row["steps"] - baseline["steps"])[m].mean(), 6),
                    }
                )
            pairs = [(a, "near") for a in ARMS[1:]] + [(a, "rear") for a in ARMS[2:]]
            pairs += [("value", "snapshot"), ("value", "diagnose")]
            if len(arms) > len(ARMS):
                pairs += [(a, "sham_" + a) for a in ARMS[3:]]
            for a, b in pairs:
                for metric in ("delivery", "steps", "wall", "drive", "catchup", "utility"):
                    if metric == "catchup" and not group.startswith("gap"):
                        continue
                    diff = result[f, a][metric] - result[f, b][metric]
                    entry = {
                        "condition": f,
                        "population": group,
                        "first": a,
                        "second": b,
                        "metric": metric,
                    }
                    effects.append({**entry, **bootstrap(diff, m, draws)})
                    if (
                        f != "healthy"
                        and group in ("scheduled", "started", "both_active")
                        and b in ARMS
                        and metric in ("delivery", "steps")
                    ):
                        hd = result["healthy", a][metric] - result["healthy", b][metric]
                        effects.append(
                            {
                                **entry,
                                "metric": metric + "_interaction",
                                **bootstrap(diff - hd, m, draws),
                            }
                        )
        if f != "healthy":
            # All arms share these pre-intervention strata, defined by the unboosted pair.
            ok = clean["finish"] > 0
            delivered = base["finish"] > 0
            for arm in ARMS[1:]:
                success = data[f, arm]["finish"] > 0
                saved = fired & ~delivered & success
                lost = fired & delivered & ~success
                transitions.append(
                    {
                        "condition": f,
                        "arm": arm,
                        "started": int(fired.sum()),
                        "healthy_only": int((fired & ok & ~delivered).sum()),
                        "restored": int((saved & ok).sum()),
                        "both_failed": int((fired & ~ok & ~delivered).sum()),
                        "other_gains": int((saved & ~ok).sum()),
                        "fault_delivered": int((fired & delivered).sum()),
                        "new_losses": int(lost.sum()),
                        "net": int(saved.sum() - lost.sum()),
                    }
                )
            live = both[..., None] & (np.arange(8) != base["victim"][..., None])
            for kind, model in restore().items():
                faulty = model(torch.from_numpy(base["x"])).numpy()[live]
                healthy = model(torch.from_numpy(clean["x"])).numpy()[live]
                diagnostics.append(
                    {
                        "condition": f,
                        "arm": kind,
                        "paired_robots": len(faulty),
                        "fault_auc": auc(faulty, healthy),
                        "p_on_fault": (faulty > 0).mean(),
                        "p_on_healthy": (healthy > 0).mean(),
                        "permission_changed": ((faulty > 0) != (healthy > 0)).mean(),
                    }
                )
    save(OUT, "recovery.csv", summary)
    save(OUT, "differences.csv", effects)
    save(OUT, "diagnosis.csv", diagnostics)
    save(OUT, "transitions.csv", transitions)
    print(
        "Verified every common prefix and replay. Wrote",
        len(summary),
        "groups and",
        len(effects),
        "contrasts.",
    )


if __name__ == "__main__":
    main()
