"""Verify paired starts, completeness and report reset-clustered differences in delivery."""

import json

import numpy as np

from experiments.handoff.report import save
from experiments.passage.effort import ARMS, GROUPS, OUT, N, panel


def interval(delta, roots):
    """One difference per reset seed. Draw clusters separately within geometry families."""
    roots = np.asarray(roots)
    x = np.asarray(delta)
    assert x.shape == roots.shape
    rng = np.random.default_rng(308)
    draws = np.zeros(10000)
    for mask in (roots < 10, roots >= 10):
        if mask.any():
            draws += rng.choice(x[mask], (10000, mask.sum())).sum(1)
    return np.round(np.percentile(draws / len(x), [2.5, 97.5]), 5)


def read_runs():
    rows = {(i, c): r for i, c, r in panel()}
    data = {}
    starts = {}
    victims = {}
    models = {}
    for line in (OUT / "effort.jsonl").read_text().splitlines():
        z = json.loads(line)
        i, c, a = z["root"], z["condition"], z["arm"]
        assert z["mission"] == rows[i, c]["id"]
        assert z["initial"] == starts.setdefault(i, z["initial"])
        assert z["seed"] == (i % 5 if a in ("gru8", "res_contact") else -1)
        assert z["sha"] == models.setdefault((a, z["seed"]), z["sha"])
        assert len(z["cross"]) == len(z["finish"]) == N
        assert all(0 <= t <= 300 for t in z["finish"] + z["cross"])
        if c == "immediate":
            assert all(t == [0] for t in z["triggers"])
            assert z["victims"] == victims.setdefault(i, z["victims"])
        assert (i, c, a) not in data
        data[i, c, a] = z
    assert len(set(starts.values())) == 20
    assert len({sha for (a, s), sha in models.items() if s == -1}) == 1
    assert data.keys() == {(i, c, a) for i, c in rows for a in ARMS}
    return data


def main():
    data = read_runs()
    results = []
    groups = {
        "all": lambda i, c: True,
        "familiar": lambda i, c: i < 10,
        "shifted": lambda i, c: i >= 10,
    }
    groups.update({g: lambda i, c, g=g: c == g for g in GROUPS})
    for group, include in groups.items():
        keys = [(i, c) for i, c, _ in panel() if include(i, c)]
        roots = sorted({i for i, c in keys})

        def array(arm, k, keys=keys):
            return np.array([data[i, c, arm][k] for i, c in keys])

        ref = array("rear", "finish") > 0
        for arm in ARMS:
            t = array(arm, "finish")
            y = t > 0
            entry = array(arm, "cross")
            both = ref & y
            delta = (ref.astype(float) - y).reshape(len(roots), -1).mean(1) * 100
            lo, hi = interval(delta, roots)
            boost = None
            if arm not in ("gru8", "res_contact"):
                total, selected, _rear, _changed = array(arm, "counts").sum(0)
                boost = round(100 * selected / total, 5)
            results.append(
                {
                    "group": group,
                    "arm": arm,
                    "n": y.size,
                    "delivered": y.sum(),
                    "delivery_pct": 100 * y.mean(),
                    "fail_before_pct": 100 * ((entry == 0) & ~y).mean(),
                    "fail_after_pct": 100 * ((entry > 0) & ~y).mean(),
                    "capped_steps": np.where(y, t, 300).mean(),
                    "eligible_boost_pct": boost,
                    "rear_wins": (ref & ~y).sum(),
                    "rear_losses": (~ref & y).sum(),
                    "both": both.sum(),
                    "rear_minus_arm_pp": round(delta.mean(), 5),
                    "low": lo,
                    "high": hi,
                    "roots_won": (delta > 0).sum(),
                    "roots_tied": (delta == 0).sum(),
                    "roots_lost": (delta < 0).sum(),
                }
            )
    save(OUT, "effort.csv", results)


if __name__ == "__main__":
    main()
