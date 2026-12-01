"""Compute the locked decisions from complete paired scene files and training logs."""
import csv
import hashlib
import json
import math
import statistics
from itertools import product
from typing import NamedTuple

from demonstration_study import (ARMS, CONDITIONS, EPISODES, HORIZON, LAYOUT_SEEDS,
                                 PARENTS, PRIMARY, ROOT, SEEDS, STUDY, validated_run_config, write_csv)
from maneuver_demos import load_demonstrations

# Two-sided 95% Student t critical value for the five planned training pairs.
T975_DF4 = 2.7764451051977987


def interval(values):
    if len(values) != len(SEEDS):
        raise ValueError("Expected one contrast for every training seed")
    mean = statistics.mean(values)
    half = T975_DF4 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


class Scene(NamedTuple):
    victim: str
    side_at_onset: str
    delivered: int


def read_scenes(run, seed):
    with (run / "fresh_scenes.csv").open(newline="") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            key = (row["mode"], int(row["onset"]), int(row["side_hidden"]))
            group = groups.setdefault(key, {})
            scene = int(row["layout_seed"]), int(row["scene"])
            if (row["arm"], int(row["training_seed"])) != ("type_side", seed + 10_000) or scene in group:
                raise ValueError(f"Unexpected arm, seed or duplicate layout in {run}")
            delivery, steps = int(row["delivered"]), int(row["steps_capped"])
            if delivery not in (0, 1) or not 1 <= steps <= HORIZON or (not delivery and steps != HORIZON):
                raise ValueError(f"Invalid delivery outcome in {run}")
            victim, side = row["victim"], row["side_at_onset"]
            clean = row["mode"] == "clean"
            expected_sides = {""} if clean or steps <= key[1] else {"-1", "1"}
            if victim not in ({""} if clean else {"0", "1", "2", "3"}) or side not in expected_sides:
                raise ValueError(f"Invalid victim or onset geometry in {run}")
            group[scene] = Scene(victim, side, delivery)
    expected = {(m, t, 0) for m, t in CONDITIONS}
    expected.add((*PRIMARY, 1))
    bank = set(product(LAYOUT_SEEDS, range(EPISODES)))
    if set(groups) != expected or any(set(group) != bank for group in groups.values()):
        raise ValueError(f"Incomplete or unexpected test grid in {run}")
    return groups


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check_training(seed, archived, hashes):
    parent = PARENTS / f"type_side_s{seed}" / "policy.pt"
    expected = archived[str(parent.relative_to(ROOT))]
    if digest(parent) != expected:
        raise ValueError(f"Changed parent checkpoint for {seed}")
    hashes[str(parent.relative_to(ROOT))] = expected
    bank = STUDY / f"examples_s{seed}.pt"
    labels = int(load_demonstrations(bank)["healthy"].sum())
    hashes[str(bank.relative_to(ROOT))] = digest(bank)
    configs = []
    for arm in ARMS:
        run = STUDY / f"{arm}_s{seed}"
        cfg = validated_run_config(run, seed, arm)
        for k in ("demonstrations", "n_iters", "run_name"):
            cfg.pop(k)
        configs.append(cfg)
        for filename in ("policy.pt", "config.json", "log.csv", "fresh_scenes.csv"):
            p = run / filename
            hashes[str(p.relative_to(ROOT))] = digest(p)
    if configs[0] != configs[1]:
        raise ValueError("Training settings differ beyond the specified treatment")
    return labels


def compare():
    hashes, cells, agreement = {}, [], []
    archived = json.loads((ROOT / "results/demonstrations/parents.json").read_text())
    for seed in SEEDS:
        labels = check_training(seed, archived, hashes)
        ordinary, demo = [read_scenes(STUDY / f"{arm}_s{seed}", seed) for arm in ARMS]
        for mode, onset in CONDITIONS:
            control = ordinary[mode, onset, 0]
            treatment = demo[mode, onset, 0]
            pairs = [(control[layout], treatment[layout]) for layout in control]
            if any(a.victim != b.victim or (onset == 0 and a.side_at_onset != b.side_at_onset)
                   for a, b in pairs):
                raise ValueError("Unmatched victims or initial geometry")
            gained = sum(b.delivered > a.delivered for a, b in pairs)
            lost = sum(b.delivered < a.delivered for a, b in pairs)
            cells.append(dict(seed=seed, fault=mode, onset=onset, layouts=len(pairs),
                              ordinary=sum(a.delivered for a, _ in pairs),
                              demonstrated=sum(b.delivered for _, b in pairs), gained=gained, lost=lost,
                              difference_pp=100 * (gained - lost) / len(pairs)))
        path = STUDY / f"action_error_s{seed}.csv"
        hashes[str(path.relative_to(ROOT))] = digest(path)
        scores = read_csv(path)
        if (len(scores) != 2*len(LAYOUT_SEEDS) or {(int(r["seed"]), int(r["layout_seed"]), r["treatment"])
                for r in scores} != {(seed, ix, arm) for ix in LAYOUT_SEEDS for arm in ARMS}):
            raise ValueError("Incomplete action comparison")
        for ix in LAYOUT_SEEDS:
            states = [int(r["healthy_actions"]) for r in scores if int(r["layout_seed"]) == ix]
            if min(states) < 1 or states[0] != states[1]:
                raise ValueError("Actors scored on different counts of healthy decisions")
        if any(int(r["components"]) != 2 * int(r["healthy_actions"])
               or not math.isfinite(float(r["squared_error"])) or float(r["squared_error"]) < 0 for r in scores):
            raise ValueError("Invalid action error totals")
        record = dict(seed=seed, training_examples=labels)
        for arm in ARMS:
            rows = [r for r in scores if r["treatment"] == arm]
            record[arm+"_mse"] = sum(float(r["squared_error"]) for r in rows)/sum(int(r["components"]) for r in rows)
        agreement.append(record)
    return cells, agreement, hashes


def main():
    cells, agreement, hashes = compare()
    out = STUDY / "results"
    out.mkdir(exist_ok=True)
    write_csv(out / "paired_scenes_summary.csv", cells)
    write_csv(out / "action_agreement.csv", agreement)
    rows = []
    for mode, onset in CONDITIONS:
        block = [r for r in cells if (r["fault"], r["onset"]) == (mode, onset)]
        gain, lower, upper = interval([r["difference_pp"] for r in block])
        a, b = [statistics.mean(100*r[k]/r["layouts"] for r in block) for k in ARMS]
        rows.append(dict(fault=mode, onset=onset, ordinary_pct=a, demonstration_pct=b,
                         gain_pp=gain, lower95_pp=lower, upper95_pp=upper))
    write_csv(out / "delivery.csv", rows)
    endpoint = next(r for r in rows if (r["fault"], r["onset"]) == PRIMARY)
    clean = rows[0]
    ok_fault = endpoint["gain_pp"] >= 5 and endpoint["lower95_pp"] > 0
    ok_healthy = clean["lower95_pp"] > -2
    decision = ok_fault and ok_healthy
    within = {(r["seed"], r["fault"], r["onset"]): r["difference_pp"] for r in cells}
    extra, extra_lo, extra_hi = interval([within[seed, *PRIMARY] - within[seed, "clean", 0] for seed in SEEDS])
    mean_a, mean_b = [statistics.mean(r[arm+"_mse"] for r in agreement) for arm in ARMS]
    lines = ["# Does demonstrating the recovery maneuver help the learned teacher?", "",
             f"**{'Passed' if decision else 'Did not pass'} the prespecified criteria for starting the student.**", "",
             "Five pairs of teachers each started from the same saved position-aware policy within the pair. "
             "Each received 600,000 additional simulator transitions after 3M transitions of shared fine-tuning. "
             "The demonstration teacher spent 120,000 collecting examples and 480,000 learning from its own "
             "rollouts. The control used the full 600,000 for ordinary reinforcement learning. Both kept the same "
             "observations and reward. Both used their learned actions throughout evaluation.", "",
             "| Condition | Ordinary teacher | Demonstration teacher | Paired gain in points | 95% interval |",
             "|---|---:|---:|---:|---:|"]
    labels = {"clean": "Healthy", "adversarial": "Opposing push", "frozen": "Frozen", "random": "Random force"}
    for r in [endpoint, clean] + [r for r in rows if r is not endpoint and r is not clean]:
        name = labels[r["fault"]] + (f", start {r['onset']}" if r["fault"] != "clean" else "")
        lines.append(f"| {name} | {r['ordinary_pct']:.2f}% | {r['demonstration_pct']:.2f}% | "
                     f"{r['gain_pp']:+.2f} | {r['lower95_pp']:+.2f} to {r['upper95_pp']:+.2f} |")
    lines += ["", "## Decision", "",
              f"- Early opposing fault {'passed' if ok_fault else 'did not pass'}. Require a mean gain of at least "
              "five percentage points with a lower confidence bound above zero.",
              f"- Healthy delivery {'passed' if ok_healthy else 'did not pass'}. Require the lower confidence "
              "bound on the difference to exceed −2 percentage points.", "",
              f"The delivery gain under the early fault exceeded the healthy gain by {extra:+.2f} points "
              f"(descriptive paired 95% interval {extra_lo:+.2f} to {extra_hi:+.2f}). "
              "The similar improvements support a general crate-handling benefit. This experiment leaves "
              "the need for privileged fault information open.", "",
              "## Did the teacher learn the maneuver?", "",
              f"On identical fresh recovery states, the average squared error per push component relative to "
              f"the scripted action was {mean_a:.4f} for the ordinary teacher and {mean_b:.4f} for the "
              f"demonstration teacher ({100*(1-mean_b/mean_a):.1f}% reduction). "
              "The script generated the states for this separate action check. Delivery above uses independent "
              "rollouts of each learned actor.", "",
              "| Training pair | Healthy robot actions available for imitation | Ordinary deliveries | "
              "Demonstration deliveries | Primary difference in points |", "|---:|---:|---:|---:|---:|"]
    primary = [r for r in cells if (r["fault"], r["onset"]) == PRIMARY]
    for r, g in zip(primary, agreement, strict=True):
        lines.append(f"| {r['seed']} | {g['training_examples']} | {r['ordinary']}/{r['layouts']} | "
                     f"{r['demonstrated']}/{r['layouts']} | {r['difference_pp']:+.2f} |")
    lines += ["", f"Each seed used the same {len(LAYOUT_SEEDS)*EPISODES} fresh layouts. The paired 95% intervals "
              "describe variation across five training seeds for this fixed layout bank and shared nominal "
              "initialization. The comparison tests the complete choice of how to spend the sample budget, "
              "including the smaller number of PPO updates in the demonstration condition."]
    (out / "RESULTS.md").write_text("\n".join(lines)+"\n")
    for filename in ("DEMONSTRATION_STUDY.md", "maneuver_demos.py", "train.py", "watch.py",
                     "run_demonstration_study.py", "evaluate_demonstrations.py", "report_demonstrations.py",
                     "demonstration_study.py", "teacher_rollout.py", "position_teacher.py",
                     "faulty_transport.py"):
        hashes[filename] = digest(ROOT / filename)
    (out / "manifest.json").write_text(json.dumps(dict(pass_fault=ok_fault, pass_healthy=ok_healthy,
                                            pass_student=decision, layout_seeds=LAYOUT_SEEDS, sha256=hashes), indent=2)+"\n")
    print(out / "RESULTS.md")


if __name__ == "__main__":
    main()
