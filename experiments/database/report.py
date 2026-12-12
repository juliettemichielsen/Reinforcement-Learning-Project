"""Compare teams evaluated on the dataset: one table per environment and team size.

Every team is evaluated with run.py into results/database/test/<team>/ (same sample for everyone):

    python -m experiments.database.run --who db_corner_r4 --split test --env corner --robots 4 \
        --sample 60 --episodes 20 --out results/database/test/db_corner_r4

Then:
    python -m experiments.database.report                     # all teams in results/database/test/
    python -m experiments.database.report --dir results/database/heldout
    python -m experiments.database.report --teams baseline db_corner_r4 student_corner_r4

Writes results/database/test/RESULTS.md (or <dir>/RESULTS.md) and prints it.
Teams are only compared on missions they all played (same ids), so the comparison is fair.
"""
import argparse
import csv
import os
from collections import defaultdict

EARLY = {"contact", "door_near", "door_entry", "turn_entry", "turn_start"}
DURING = {"door_straddle", "turn_mid"}
TYPE_NAMES = {"frozen": "frozen", "random": "random", "adversarial": "wrong way", "partial": "half power"}


def fault_groups(faults):
    """Which groups a mission's faults belong to (a mission can be in several)."""
    if faults == "healthy":
        return ["healthy"]
    parts = [f.split("|") for f in faults.split(";")]
    groups = ["faulted"]
    if len(parts) == 2:
        groups.append("two faults")
    else:
        ftype, robot, start, _ = parts[0]
        groups.append(TYPE_NAMES.get(ftype, ftype))
        if robot == "farthest":
            groups.append("bystander")
        if start == "step:0":
            groups.append("from start")
        elif start in EARLY:
            groups.append("early")
        elif start in DURING or start.startswith("progress"):
            groups.append("during")
    return groups


def load(dirpath, teams=None):
    """{(env, robots): {team: {mission id: row}}}"""
    out = defaultdict(dict)
    for team in sorted(os.listdir(dirpath)):
        path = os.path.join(dirpath, team, "summary.csv")
        if (teams and team not in teams) or not os.path.exists(path):
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                out[(r["env"], r["robots"])].setdefault(team, {})[r["id"]] = r
    return out


def mean(xs):
    xs = [float(x) for x in xs if x not in ("", None)]
    return sum(xs) / len(xs) if xs else None


def fmt(x):
    return "–" if x is None else f"{x:.2f}"


COLUMNS = ["all", "healthy", "faulted", "from start", "early", "during", "two faults",
           "frozen", "random", "wrong way", "half power", "bystander"]


def table(by_team):
    teams = sorted(by_team)
    shared = set.intersection(*(set(m) for m in by_team.values()))
    if not shared:
        return None, 0
    lines = ["| team | " + " | ".join(COLUMNS) + " | mean fault cost | cost when fault started |",
             "|---" * (len(COLUMNS) + 3) + "|"]
    for team in teams:
        rows = [by_team[team][i] for i in shared]
        cells = []
        for col in COLUMNS:
            pick = rows if col == "all" else [r for r in rows if col in fault_groups(r["faults"])]
            cells.append(fmt(mean(r["delivered"] for r in pick)))
        cost = mean(r["fault_cost"] for r in rows)
        cost_started = mean(r.get("fault_cost_started", "") for r in rows)
        lines.append(f"| {team} | " + " | ".join(cells) + f" | {fmt(cost)} | {fmt(cost_started)} |")
    return "\n".join(lines), len(shared)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=os.path.join("results", "database", "test"))
    p.add_argument("--teams", nargs="+", default=None)
    args = p.parse_args()
    data = load(args.dir, args.teams)
    if not data:
        raise SystemExit(f"No summary.csv files found in {args.dir}/<team>/")
    order = {"open": 0, "doorway": 1, "corner": 2}
    md = [f"# Results: {args.dir}",
          "",
          "Share of episodes delivered, averaged over missions. Only missions every team in a table "
          "played are used. Columns: `from start` / `early` / `during` = when a single fault hits; "
          "`bystander` = the farthest robot fails (control); `mean fault cost` = healthy twin minus "
          "faulted, averaged over faulted missions; `cost when fault started` = the same, but only on "
          "episodes where the fault actually started, compared with the same episodes of the healthy "
          "twin (late faults often never start because the team doesn't get that far).",
          ""]
    for key in sorted(data, key=lambda k: (order.get(k[0], 9), int(k[1]))):
        t, n = table(data[key])
        md += [f"## {key[0]}, {key[1]} robots ({n} missions)", "",
               t or "No missions in common between these teams.", ""]
    text = "\n".join(md)
    with open(os.path.join(args.dir, "RESULTS.md"), "w") as f:
        f.write(text)
    print(text)
    print(f"\nsaved {os.path.join(args.dir, 'RESULTS.md')}")


if __name__ == "__main__":
    main()
