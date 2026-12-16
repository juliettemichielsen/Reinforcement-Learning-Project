"""Compare throughput, crate-wall contact and motion costs on identical attempted missions."""

import json
import zipfile

import numpy as np

from experiments.handoff.report import save
from experiments.passage.effort import GROUPS, OUT, N, panel
from experiments.passage.effort_report import interval, read_runs
from experiments.passage.measure import DEST, POLICIES

RAW = (
    "finish",
    "cross",
    "touch_steps",
    "contacts",
    "longest",
    "deep_steps",
    "crate_path",
    "fleet_path",
    "drive",
    "reverse",
    "retreat",
    "away_after",
    "blocked",
    "scrub",
    "closest_gap",
    "net",
)


def records(arm):
    if DEST.is_dir():
        for i, c, r in panel():
            yield i, c, r, json.loads((DEST / f"{i:02}_{c}_{arm}.json").read_text())
    else:
        with zipfile.ZipFile(DEST.with_suffix(".zip")) as archive:
            for i, c, r in panel():
                yield i, c, r, json.loads(archive.read(f"{i:02}_{c}_{arm}.json"))


def load(arm, ref):
    data = []
    for i, c, r, z in records(arm):
        assert (i, c, r["id"], arm) == (z["root"], z["condition"], z["mission"], z["arm"])
        assert z["initial"] == ref[i, c, "rear"]["initial"]
        if (i, c, arm) in ref:
            for field in ("finish", "cross", "seed"):
                assert z[field] == ref[i, c, arm][field], (i, c, arm, field)
        data.append(z)
    d = {k: np.array([r[k] for r in data], dtype=float).reshape(20, 4, N) for k in RAW}
    assert all(np.isfinite(m).all() for m in d.values())
    t = d["finish"]
    y = t > 0
    touch = d["touch_steps"] > 0
    assert np.array_equal(touch, d["closest_gap"] < 0)
    assert np.array_equal(touch, d["contacts"] > 0)
    assert np.all(d["net"] <= d["crate_path"] + 1e-5)
    d.update(
        delivered=y * 100.0,
        steps=np.where(y, t, 300),
        any_contact=touch * 100.0,
        no_contact_success=(y & ~touch) * 100.0,
        no_deep_success=(y & (d["deep_steps"] == 0)) * 100.0,
        sustained=(d["longest"] >= 10) * 100.0,
        returned=(d["retreat"] > 0) * 100.0,
        over_margin_success=(y & (d["closest_gap"] >= 0.02)) * 100.0,
        by200=(y & (t <= 200)) * 100.0,
        by250=(y & (t <= 250)) * 100.0,
        clean250=(y & ~touch & (t <= 250)) * 100.0,
        with_retouch=(d["contacts"] >= 2) * 100.0,
        early_finish=np.where(y, 300 - t, 0),
        detour=d["crate_path"] - d["net"],
    )
    for threshold in (25, 50, 100, 150):
        d[f"continuous_{threshold}"] = 100.0 * (d["longest"] >= threshold)
    assert np.all(d["longest"] <= d["touch_steps"])
    assert np.all(d["touch_steps"] <= d["steps"])
    return d


def aggregate(d, mask):
    y = d["delivered"][mask] > 0
    stats = {k: round(m[mask].mean(), 6) for k, m in d.items() if k not in ("finish", "cross")}
    return {
        "n": y.size,
        "delivered_n": y.sum(),
        **stats,
        "deliveries_per_1k": round(1000 * y.sum() / d["steps"][mask].sum(), 6),
        "drive_per_delivery": round(d["drive"][mask].sum() / y.sum(), 6),
        "fleet_per_delivery": round(d["fleet_path"][mask].sum() / y.sum(), 6),
        "wall_steps_p90": np.percentile(d["touch_steps"][mask], 90),
    }


def main():
    ref = read_runs()
    measures = {a: load(a, ref) for a in POLICIES}
    print(
        "All starts match. Six overlapping policies exactly reproduce delivery and crossing times."
    )
    roots, conditions = np.indices((20, 4))
    groups = {"all": roots >= 0, "familiar": roots < 10, "shifted": roots >= 10}
    groups.update({k: conditions == j for j, k in enumerate(GROUPS)})
    groups.update(
        {
            k: np.array([s in r["id"] for i, c, r in panel()]).reshape(20, 4)
            for k, s in (
                ("clean_noise", "a0.00"),
                ("noisy", "a0.10"),
                ("narrow", "w0.45"),
                ("wide", "w0.90"),
            )
        }
    )
    summary = []
    for name, mask in groups.items():
        for a, d in measures.items():
            summary.append({"group": name, "arm": a, **aggregate(d, mask)})
    save(OUT, "passage.csv", summary)
    pairs = []
    contrasts = []
    columns = (
        "delivered",
        "no_contact_success",
        "no_deep_success",
        "any_contact",
        "touch_steps",
        "contacts",
        "steps",
        "by200",
        "by250",
        "clean250",
        "sustained",
        "continuous_25",
        "continuous_50",
        "continuous_100",
        "continuous_150",
        "drive",
        "fleet_path",
        "reverse",
        "retreat",
        "blocked",
        "scrub",
        "detour",
        "crate_path",
        "over_margin_success",
    )
    for a in ("rear", "clear", "near", "align", "radial"):
        d = measures[a]
        for b, e in measures.items():
            if a == b:
                continue
            common = (d["finish"] > 0) & (e["finish"] > 0)
            for metric in columns:
                v, w = d[metric], e[metric]
                pairs.append(
                    {
                        "arm": a,
                        "comparison": b,
                        "metric": metric,
                        "common": common.sum(),
                        "arm_mean": round(v[common].mean(), 6),
                        "comparison_mean": round(w[common].mean(), 6),
                        "difference": round((v[common] - w[common]).mean(), 6),
                    }
                )
                delta = (v - w).mean((1, 2))
                low, high = interval(delta, np.arange(20))
                contrasts.append(
                    {
                        "arm": a,
                        "comparison": b,
                        "metric": metric,
                        "difference": round(delta.mean(), 6),
                        "low": low,
                        "high": high,
                    }
                )
    save(OUT, "paired_deliveries.csv", pairs)
    save(OUT, "passage_contrasts.csv", contrasts)
    curves = []
    for arm, d in measures.items():
        for b in range(0, 301, 5):
            hit = (d["finish"] > 0) & (d["finish"] <= b)
            curves.append(
                {
                    "arm": arm,
                    "deadline": b,
                    "delivered_pct": 100 * hit.mean(),
                    "no_contact_delivery_pct": 100 * (hit & (d["contacts"] == 0)).mean(),
                }
            )
    save(OUT, "deadline_curve.csv", curves)
    trade = []
    for arm, d in measures.items():
        for budget in range(301):
            hit = (d["finish"] > 0) & (d["touch_steps"] <= budget)
            trade.append(
                {"arm": arm, "wall_steps_allowed": budget, "delivered_pct": 100 * hit.mean()}
            )
    save(OUT, "contact_curve.csv", trade)


if __name__ == "__main__":
    main()
