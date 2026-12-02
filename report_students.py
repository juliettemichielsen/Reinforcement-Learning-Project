"""Make the student paper tables from paired episode outcomes and action errors."""

import csv
import hashlib
import json
import math
from itertools import product
from statistics import mean

from demonstration_study import CONDITIONS, EPISODES, HORIZON, PRIMARY, ROOT, SEEDS, STUDY, write_csv
from report_demonstrations import interval
from run_student_study import ARMS, FRESH, NOMINAL, OUTPUT, source_teacher, verify

ROLES = (*ARMS, "teacher")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def tables():
    counts, action_rows = [], []
    bank = set(product(FRESH, range(EPISODES)))
    grid = set(product(ROLES, CONDITIONS))
    for seed in SEEDS:
        for arm in ARMS:
            verify(OUTPUT / f"{arm}_s{seed}", arm, seed)
        run = OUTPUT / f"eval_s{seed}"
        groups = {}
        for r in read_rows(run / "scenes.csv"):
            key = r["role"], (r["mode"], int(r["onset"]))
            layout = int(r["layout"]), int(r["scene"])
            group = groups.setdefault(key, {})
            delivered, steps = int(r["delivered"]), int(r["steps_capped"])
            if (
                int(r["seed"]) != seed
                or layout in group
                or delivered not in (0, 1)
                or not 1 <= steps <= HORIZON
                or (not delivered and steps != HORIZON)
            ):
                raise ValueError(f"Invalid episode in {run}")
            group[layout] = (r["victim"], r["side"], delivered)
        if set(groups) != grid or any(set(g) != bank for g in groups.values()):
            raise ValueError(f"Incomplete delivery grid in {run}")
        for condition in CONDITIONS:
            direct, student, teacher = [groups[role, condition] for role in ROLES]
            for i in bank:
                if not direct[i][0] == student[i][0] == teacher[i][0]:
                    raise ValueError("Different faulty robots")
                if condition[1] == 0 and not direct[i][1] == student[i][1] == teacher[i][1]:
                    raise ValueError("Different initial geometry")
            row = dict(seed=seed, mode=condition[0], onset=condition[1], layouts=len(bank))
            for role in ROLES:
                row[role] = sum(outcome[2] for outcome in groups[role, condition].values())
            row["gained_vs_direct"] = sum(student[i][2] > direct[i][2] for i in bank)
            row["lost_vs_direct"] = sum(student[i][2] < direct[i][2] for i in bank)
            counts.append(row)
        records = read_rows(run / "actions.csv")
        expected = set(product(ARMS, FRESH))
        if (
            len(records) != len(expected)
            or {(r["role"], int(r["layout"])) for r in records} != expected
            or any(int(r["seed"]) != seed for r in records)
        ):
            raise ValueError("Incomplete action probe")
        for layout in FRESH:
            n = [int(r["healthy_actions"]) for r in records if int(r["layout"]) == layout]
            if n[0] <= 0 or n[0] != n[1]:
                raise ValueError("Unmatched action counts")
        row = dict(seed=seed)
        for role in ARMS:
            rs = [r for r in records if r["role"] == role]
            total = sum(float(r["squared_error"]) for r in rs)
            if not math.isfinite(total) or total < 0:
                raise ValueError("Invalid action error")
            row["healthy_actions"] = sum(int(r["healthy_actions"]) for r in rs)
            row[role + "_mse"] = total / (2 * row["healthy_actions"])
        action_rows.append(row)
    return counts, action_rows


def plot_results(counts, actions, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = [r for r in counts if (r["mode"], r["onset"]) == PRIMARY]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    panels = [
        (
            ROLES,
            [[100 * r[k] / r["layouts"] for k in ROLES] for r in primary],
            "Crates delivered (%)",
            "Early opposing fault",
        ),
        (
            ARMS,
            [[r[k + "_mse"] for k in ARMS] for r in actions],
            "Squared error per force component",
            "Copying the recovery action",
        ),
    ]
    names = {"direct": "Direct RL", "student": "Student", "teacher": "Teacher"}
    for ax, (roles, rows, ylabel, title) in zip(axes, panels, strict=True):
        xs = list(range(len(roles)))
        for values in rows:
            ax.plot(xs, values, color="#97a6ad", lw=1, marker=".", alpha=0.7)
        ax.plot(xs, list(map(mean, zip(*rows))), color="#15546b", lw=2.5, marker="o")
        ax.set(xticks=xs, xticklabels=[names[k] for k in roles], ylabel=ylabel, title=title)
        ax.margins(x=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    counts, actions = tables()
    dest = OUTPUT / "results"
    dest.mkdir(exist_ok=True)
    write_csv(dest / "paired_deliveries.csv", counts)
    write_csv(dest / "action_fidelity.csv", actions)
    by_condition = {}
    for condition in CONDITIONS:
        subset = [r for r in counts if (r["mode"], r["onset"]) == condition]
        rates = {role: mean(100 * r[role] / r["layouts"] for r in subset) for role in ROLES}
        for ref in ("direct", "teacher"):
            avg, lo, hi = interval([100 * (r["student"] - r[ref]) / r["layouts"] for r in subset])
            rates.update({f"vs_{ref}": avg, f"vs_{ref}_lo": lo, f"vs_{ref}_hi": hi})
        by_condition[condition] = rates
    write_csv(dest / "delivery.csv", [dict(mode=m, onset=t, **r) for (m, t), r in by_condition.items()])
    main_fault, healthy = by_condition[PRIMARY], by_condition["clean", 0]
    fault_pass = main_fault["vs_direct"] >= 5 and main_fault["vs_direct_lo"] > 0
    healthy_pass = healthy["vs_direct_lo"] > -2
    teacher_pass = main_fault["vs_teacher_lo"] > -5
    error_gap, lo, hi = interval([r["direct_mse"] - r["student_mse"] for r in actions])
    direct_mse, student_mse = [mean(r[k + "_mse"] for r in actions) for k in ARMS]

    def ci(r, ref):
        return f"{r['vs_' + ref]:+.2f} ({r['vs_' + ref + '_lo']:+.2f} to {r['vs_' + ref + '_hi']:+.2f})"

    def verdict(condition):
        return "passed" if condition else "did not pass"

    lines = [
        "# Can a robot learn recovery using its own observations?",
        "",
        "Five pairs of local policies started from the same nominal checkpoint. Each trained for 600,000 "
        "new simulator transitions. For the student, the paired frozen teacher labeled states that "
        "the student visited. The student chose every executed action. Both local actors used the same "
        "11 current observation values. Teacher labels and simulator fault flags were unavailable to both "
        "deployed local actors.",
        "",
        "| Fault and onset | Direct MAPPO | Student | Privileged teacher | Student minus direct, pp (95% CI) | "
        "Student minus teacher, pp (95% CI) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "clean": "Healthy",
        "adversarial": "Opposing push",
        "frozen": "Frozen",
        "random": "Random force",
    }
    for mode, onset in [PRIMARY, ("clean", 0), *[c for c in CONDITIONS if c not in (PRIMARY, ("clean", 0))]]:
        r = by_condition[mode, onset]
        label = labels[mode] + (f", action {onset}" if mode != "clean" else "")
        lines.append(
            f"| {label} | {r['direct']:.2f}% | {r['student']:.2f}% | {r['teacher']:.2f}% | "
            f"{ci(r, 'direct')} | {ci(r, 'teacher')} |"
        )
    lines += [
        "",
        "## Recovery behavior",
        "",
        f"On the same {sum(r['healthy_actions'] for r in actions):,} healthy-robot decisions during first "
        "contact and the remainder of the active fault, the mean squared difference from the teacher’s "
        f"push was {direct_mse:.4f} for direct MAPPO and {student_mse:.4f} for the student "
        f"({100 * (1 - student_mse / direct_mse):.1f}% less error). The paired error difference was "
        f"{error_gap:.4f} (95% interval {lo:.4f} to {hi:.4f}). Each training seed has equal weight. "
        "The teacher generated these recovery trajectories. Delivery is measured on separate rollouts "
        "in which each policy controls its own team.",
        "",
        "## Fixed decisions",
        "",
        f"- Closer imitation of teacher recovery actions {verdict(lo > 0)}. Require the lower bound on "
        "direct minus student error to exceed zero.",
        f"- Meaningful delivery gain {verdict(fault_pass)}. Require at least five points over direct MAPPO "
        "in early opposing faults, with a lower bound above zero.",
        f"- Healthy performance {verdict(healthy_pass)}. Require the lower bound on student minus direct to exceed −2 points.",
        f"- Within five delivery points of the privileged teacher {verdict(teacher_pass)}. Require the "
        "lower bound on student minus teacher to exceed −5 points in the primary condition.",
        "",
        "Intervals describe training-seed variation on the same 400 fresh layouts. The teacher had privileged "
        "observations and 3.6M prior fault-aware training transitions. Its training and inference for labeling "
        "carry extra cost beyond the student’s 600,000 transitions. These results apply to a memoryless "
        "local policy and the tested simulator conditions.",
        "",
        "[Per-seed delivery counts](paired_deliveries.csv) · [Per-seed action errors](action_fidelity.csv) · "
        "[Delivery rates and intervals](delivery.csv)",
    ]
    plot_results(counts, actions, dest / "student_results.png")
    lines += [
        "",
        "![Paired results across the five seeds](student_results.png)",
        "",
        "Gray lines show training pairs. The dark line shows their mean.",
    ]
    (dest / "RESULTS.md").write_text("\n".join(lines) + "\n")
    paths = [
        ROOT / NOMINAL,
        ROOT / "STUDENT_STUDY.md",
        ROOT / "train.py",
        ROOT / "run_student_study.py",
        ROOT / "student_distillation.py",
        ROOT / "evaluate_students.py",
        ROOT / "report_students.py",
    ]
    references = json.loads((STUDY / "results/manifest.json").read_text())["sha256"]
    for seed in SEEDS:
        source = source_teacher(seed) / "policy.pt"
        if references[str(source.relative_to(ROOT))] != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"Unrecognized source teacher for seed {seed}")
        paths.extend([source, OUTPUT / f"eval_s{seed}/scenes.csv", OUTPUT / f"eval_s{seed}/actions.csv"])
        paths.extend(
            OUTPUT / f"{arm}_s{seed}" / name
            for arm in ARMS
            for name in ("policy.pt", "config.json", "log.csv")
        )
    manifest = dict(
        training_seeds=[40_000 + s for s in SEEDS],
        layout_seeds=FRESH,
        sample_budget=600_000,
        closer_actions=lo > 0,
        meaningful_gain=fault_pass,
        healthy_guardrail=healthy_pass,
        within_teacher_margin=teacher_pass,
        sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
