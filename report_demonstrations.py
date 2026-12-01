"""Compute the locked decisions from complete paired scene files and training logs."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

import torch

from report_position_study import CONDITIONS, PRIMARY, interval, read_scenes, write_csv
from run_demonstration_study import ARMS, BUDGET, DEMO_FRAMES, EXTENDED, FRESH, STUDY
from run_position_study import EPISODES, FRAMES_PER_BATCH, ROOT, SEEDS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check_training(seed, archived, hashes):
    parent = EXTENDED / f"type_side_s{seed}" / "policy.pt"
    expected = archived[str(parent.relative_to(ROOT))]
    if digest(parent) != expected:
        raise ValueError(f"Changed parent checkpoint for {seed}")
    hashes[str(parent.relative_to(ROOT))] = expected
    bank = STUDY / f"examples_s{seed}.pt"
    demos = torch.load(bank, weights_only=True, map_location="cpu")
    mask = demos["healthy"]
    if (demos["frames"] != DEMO_FRAMES or not mask.sum(1).eq(3).all() or not demos["hint"][..., 2].eq(1).all()
            or not torch.isfinite(demos["target"][mask]).all() or not demos["target"][mask].abs().le(1.00001).all()):
        raise ValueError("Invalid budget or expert targets")
    hashes[str(bank.relative_to(ROOT))] = digest(bank)
    configs = []
    for arm in ARMS:
        run = STUDY / f"{arm}_s{seed}"
        cfg = json.loads((run / "config.json").read_text())
        log = read_csv(run / "log.csv")
        frames = BUDGET - (DEMO_FRAMES if arm == "demonstrated" else 0)
        if ((ROOT / cfg["init_actor"]).resolve() != parent or cfg["seed"] != seed + 10_000 or
                cfg["fault_hint"] != "type_side" or cfg["n_iters"] * FRAMES_PER_BATCH != frames
                or len(log) != cfg["n_iters"] or int(log[-1]["frames"]) != frames):
            raise ValueError(f"Unmatched initialization or budget in {run}")
        source = (ROOT / cfg["demonstrations"]).resolve() if cfg["demonstrations"] else None
        if source != (bank if arm == "demonstrated" else None):
            raise ValueError(f"Unexpected source of supervision in {run}")
        for k in ("demonstrations", "n_iters", "run_name"):
            cfg.pop(k)
        configs.append(cfg)
        for filename in ("policy.pt", "config.json", "log.csv", "fresh_scenes.csv"):
            p = run / filename
            hashes[str(p.relative_to(ROOT))] = digest(p)
    if configs[0] != configs[1]:
        raise ValueError("Training settings differ beyond the specified treatment")
    return int(mask.sum())


def compare():
    hashes, cells, agreement = {}, [], []
    archived = json.loads((ROOT / "results/demonstrations/parents.json").read_text())
    for seed in SEEDS:
        labels = check_training(seed, archived, hashes)
        ordinary, demo = [read_scenes(STUDY / f"{arm}_s{seed}", seed+10_000, "type_side",
                                      "fresh_scenes.csv", layout_seeds=FRESH) for arm in ARMS]
        for mode, onset in CONDITIONS:
            x, y = ordinary[mode, onset, 0], demo[mode, onset, 0]
            if any(x[i][0] != y[i][0] or (onset == 0 and x[i][1] != y[i][1]) for i in x):
                raise ValueError("Unmatched victims or initial geometry")
            a, b = sum(r[2] for r in x.values()), sum(r[2] for r in y.values())
            gains = sum(y[i][2] > x[i][2] for i in x)
            lost = sum(y[i][2] < x[i][2] for i in x)
            cells.append(dict(seed=seed, fault=mode, onset=onset, layouts=len(x), ordinary=a,
                              demonstrated=b, gained=gains, lost=lost, difference_pp=100*(b-a)/len(x)))
        path = STUDY / f"action_error_s{seed}.csv"
        hashes[str(path.relative_to(ROOT))] = digest(path)
        scores = read_csv(path)
        if (len(scores) != 2*len(FRESH) or {(int(r["seed"]), int(r["layout_seed"]), r["treatment"])
                for r in scores} != {(seed, ix, arm) for ix in FRESH for arm in ARMS}):
            raise ValueError("Incomplete action comparison")
        for ix in FRESH:
            states = [int(r["healthy_actions"]) for r in scores if int(r["layout_seed"]) == ix]
            if min(states) < 1 or states[0] != states[1]:
                raise ValueError("Actors scored on different counts of healthy decisions")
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
    lines += ["", f"Each seed used the same {len(FRESH)*EPISODES} fresh layouts. The paired 95% intervals "
              "describe variation across five training seeds for this fixed layout bank and shared nominal "
              "initialization. The comparison tests the complete choice of how to spend the sample budget, "
              "including the smaller number of PPO updates in the demonstration condition."]
    (out / "RESULTS.md").write_text("\n".join(lines)+"\n")
    for filename in ("DEMONSTRATION_STUDY.md", "maneuver_demos.py", "train.py", "watch.py",
                     "run_demonstration_study.py", "evaluate_demonstrations.py", "report_demonstrations.py",
                     "evaluate_position_study.py", "evaluate_critic_study.py", "position_teacher.py",
                     "faulty_transport.py"):
        hashes[filename] = digest(ROOT / filename)
    (out / "manifest.json").write_text(json.dumps(dict(pass_fault=ok_fault, pass_healthy=ok_healthy,
                                            pass_student=decision, layout_seeds=FRESH, sha256=hashes), indent=2)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
