"""Generate the scenario database (manifest CSV).

    python -m experiments.database.generate                       # default grid -> results/database/manifest.csv
    python -m experiments.database.generate --config my_grid.json # your own grid (same keys as DEFAULT_GRID)
    python -m experiments.database.generate --print_default > my_grid.json   # start from the default

Every combination of layout x robots x fault setup x noise x seed becomes one row.

Splits are decided by the seed: every layout gets some seeds for training, one for development
(calibrating, choosing settings) and some for testing. A seed fixes the starting positions, so
test rows are familiar layout types with fresh starting positions, and a layout, its mirrors and
its healthy/faulted/noisy versions (same seed) always share a split:
    train / dev / test   by seed (default 0-2 / 3 / 4-5)
    heldout              held-out combinations (HELDOUT_RULES) in test groups: never trained on
    excluded             held-out combinations that fell in train/dev groups: never used at all,
                         so training never sees these combinations
Freeze the manifest (commit it) before anyone trains on it.
"""
import argparse
import itertools
import json
import os

from transport.database import make_row, parse_faults, write_manifest

OUT = os.path.join("results", "database", "manifest.csv")

# fault moments per environment: EARLY = before / at the start of the maneuver, MID = during it
EVENTS = {
    "open": {"EARLY": "contact", "MID": "progress:0.5"},
    "doorway": {"EARLY": "door_near", "MID": "door_straddle"},
    "corner": {"EARLY": "turn_entry", "MID": "turn_mid"},
}

DEFAULT_GRID = {
    "layouts": {
        "open": [{}],
        "doorway": [{"door_width": w, "door_y": 0.3} for w in (0.9, 0.6, 0.45)],
        "corner": [{"width": w, "exit_width": e, "crate_length": l}
                   for w, e, l in ((0.9, 0.9, 0.3), (0.7, 0.7, 0.3), (0.5, 0.5, 0.3),
                                   (0.7, 0.7, 0.5), (0.7, 0.45, 0.5))],
    },
    "mirrors": [0, 1, 2, 3],
    "robots": [4, 8],
    # each entry: faults separated by ';', each type|robot|start|duration (EARLY/MID filled per env)
    "fault_sets": [
        "healthy",
        "frozen|closest|step:0|perm",
        "random|closest|step:0|perm",
        "adversarial|closest|step:0|perm",
        "frozen|closest|EARLY|perm",
        "frozen|closest|MID|perm",
        "adversarial|closest|MID|perm",
        "partial|closest|MID|perm",
        "frozen|farthest|MID|perm",
        "frozen|closest|MID|75",
        "frozen|closest|EARLY|perm;frozen|closest|MID|perm",
        "frozen|closest|EARLY|perm;adversarial|closest|MID|perm",
    ],
    "noise": [[0.0, 0.0], [0.1, 0.02]],  # [action, state]
    "seeds": {"train": [0, 1, 2], "dev": [3], "test": [4, 5]},
}


# ---------- held-out combinations ----------
def _rule_tight_door_early_pusher(env, geom, faults, noise):
    """Tight doorway, the pusher nearest the crate fails just before / at entry."""
    return env == "doorway" and geom["door_width"] <= 0.45 and any(
        f["robot"] == "closest" and f["start"] in ("door_near", "door_entry") for f in faults)


def _rule_long_crate_tight_turn_partial(env, geom, faults, noise):
    """Long crate in a tight corner, a pusher drops to half power halfway round."""
    return (env == "corner" and geom["crate_length"] >= 0.5 and geom["exit_width"] <= 0.5
            and any(f["type"] == "partial" and f["start"] == "turn_mid" for f in faults))


def _rule_temporary_fault_mid_turn(env, geom, faults, noise):
    """A temporary (burst) fault halfway round the corner (bursts elsewhere are trained on)."""
    return env == "corner" and any(f["duration"] is not None and f["start"] == "turn_mid" for f in faults)


HELDOUT_RULES = [_rule_tight_door_early_pusher, _rule_long_crate_tight_turn_partial,
                 _rule_temporary_fault_mid_turn]


def is_heldout(env, geom, faults, noise):
    return any(rule(env, geom, faults, noise) for rule in HELDOUT_RULES)


def generate(grid):
    rows, seen = [], set()
    seed_split = {}
    for name, seeds in grid["seeds"].items():
        for sd in seeds:
            if sd in seed_split:
                raise ValueError(f"seed {sd} is in two splits")
            seed_split[sd] = name
    for env, layouts in grid["layouts"].items():
        mirrors = [0] if env == "open" else grid["mirrors"]
        for geom0, mirror, robots, fset, (a, s), seed in itertools.product(
                layouts, mirrors, grid["robots"], grid["fault_sets"], grid["noise"], sorted(seed_split)):
            geom = dict(geom0)
            if env != "open":
                geom["mirror"] = mirror
            text = fset
            for k, v in EVENTS[env].items():
                text = text.replace(k, v)
            faults = parse_faults(text)
            row = make_row(env, geom, robots, faults, a, s, seed)
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            split = seed_split[seed]
            if is_heldout(env, geom, faults, dict(action=a, state=s)):
                split = "heldout" if split == "test" else "excluded"
            row["split"] = split
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="JSON file with the grid (keys as DEFAULT_GRID)")
    p.add_argument("--out", default=OUT)
    p.add_argument("--print_default", action="store_true", help="print the default grid as JSON and stop")
    args = p.parse_args()
    if args.print_default:
        print(json.dumps(DEFAULT_GRID, indent=2))
        return
    grid = dict(DEFAULT_GRID)
    if args.config:
        grid.update(json.load(open(args.config)))
    rows = generate(grid)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_manifest(args.out, rows)
    counts = {}
    for r in rows:
        counts[(r["env"], r["split"])] = counts.get((r["env"], r["split"]), 0) + 1
    print(f"saved {args.out}: {len(rows)} rows")
    for env in grid["layouts"]:
        print(f"  {env:8s}", "  ".join(f"{s} {counts.get((env, s), 0)}"
                                     for s in ("train", "dev", "test", "heldout", "excluded")))


if __name__ == "__main__":
    main()
