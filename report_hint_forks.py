"""Summarize paired changes in delivery, command vectors, and crate progress."""

import csv
import hashlib
import json
import math
from itertools import product
from statistics import mean

from demonstration_study import EPISODES, HORIZON, ROOT, SEEDS, write_csv
from evaluate_hint_forks import LAYOUTS, ONSETS, RESULTS
from report_demonstrations import interval
from run_student_study import OUTPUT, NOMINAL, source_teacher, verify

ROLES = ("real", "masked")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(rows, seed, onset):
    rows = [r for r in rows if int(r["onset"]) == onset]
    data = {(r["role"], int(r["layout"]), int(r["scene"])): r for r in rows}
    expected = set(product(ROLES, LAYOUTS, range(EPISODES)))
    if len(rows) != len(expected) or set(data) != expected or any(int(r["seed"]) != seed for r in rows):
        raise ValueError("Incomplete or duplicate fork data")
    return data


def summarize():
    arm_rows, contrasts = [], []
    files = [ROOT / NOMINAL]
    original = json.loads((OUTPUT / "results/manifest.json").read_text())["sha256"]
    for seed in SEEDS:
        teacher = source_teacher(seed) / "policy.pt"
        real = OUTPUT / f"student_s{seed}"
        masked = OUTPUT / f"masked_s{seed}"
        for path in (ROOT / NOMINAL, teacher, real / "policy.pt"):
            if hashlib.sha256(path.read_bytes()).hexdigest() != original[str(path.relative_to(ROOT))]:
                raise ValueError(f"Checkpoint differs from original student study: {path}")
        files.extend([teacher, real / "policy.pt", masked / "policy.pt"])
        configs = []
        for arm, run in (("student", real), ("masked", masked)):
            verify(run, arm, seed)
            config = json.loads((run / "config.json").read_text())
            for key in ("mask_teacher_hint", "run_name"):
                config.pop(key, None)
            configs.append(config)
            files.extend([run / "log.csv", run / "config.json"])
        if configs[0] != configs[1]:
            raise ValueError("Training settings differ beyond the label intervention")
        directory = RESULTS / f"eval_s{seed}"
        scene_file, probe_file = directory / "delivery_forks.csv", directory / "push_probe.csv"
        files.extend([scene_file, probe_file])
        outcomes, probes = read(scene_file), read(probe_file)
        for onset in ONSETS:
            delivery, probe = indexed(outcomes, seed, onset), indexed(probes, seed, onset)
            for layout, scene in product(LAYOUTS, range(EPISODES)):
                a, b = [delivery[role, layout, scene] for role in ROLES]
                x, y = [probe[role, layout, scene] for role in ROLES]
                if (a["fork_hash"], a["victim"]) != (b["fork_hash"], b["victim"]) or (
                    x["first_contact"],
                    x["decisions"],
                ) != (y["first_contact"], y["decisions"]):
                    raise ValueError("Different fork states, victims, or action windows")
            by_role = {}
            for role in ROLES:
                d = [r for (name, *_), r in delivery.items() if name == role]
                q = [r for (name, *_), r in probe.items() if name == role]
                pairs = [(int(r["clean_step"]), int(r["fault_step"])) for r in d]
                if not all(1 <= t <= HORIZON + 1 for pair in pairs for t in pair):
                    raise ValueError("Invalid first delivery")
                c = sum(a <= HORIZON for a, b in pairs)
                f = sum(b <= HORIZON for a, b in pairs)
                lost = sum(a <= HORIZON < b for a, b in pairs)
                rescued = sum(b <= HORIZON < a for a, b in pairs)
                n = sum(int(r["decisions"]) for r in q)
                if not n or c - f != lost - rescued:
                    raise ValueError("Unmatched delivery or missing action measurements")
                value = dict(
                    seed=seed,
                    onset=onset,
                    role=role,
                    layouts=len(d),
                    healthy_pct=100 * c / len(d),
                    fault_pct=100 * f / len(d),
                    penalty_pp=100 * (c - f) / len(d),
                    lost=lost,
                    rescued=rescued,
                    clean_progress=mean(float(r["clean_progress"]) for r in d),
                    fault_progress=mean(float(r["fault_progress"]) for r in d),
                    probe_decisions=n,
                    probe_layouts=sum(int(r["decisions"]) > 0 for r in q),
                    push_change=sum(float(r["sum_change"]) for r in q) / n,
                    goal_component=sum(float(r["sum_goal_component"]) for r in q) / n,
                    clean_magnitude=sum(float(r["sum_clean_magnitude"]) for r in q) / n,
                )
                if not all(math.isfinite(x) for x in value.values() if isinstance(x, float)):
                    raise ValueError("Nonfinite fork metric")
                by_role[role] = value
                arm_rows.append(value)
            a, b = [by_role[role] for role in ROLES]
            contrasts.append(
                dict(
                    seed=seed,
                    onset=onset,
                    penalty_saved=b["penalty_pp"] - a["penalty_pp"],
                    faulted_gain=a["fault_pct"] - b["fault_pct"],
                    healthy_gain=a["healthy_pct"] - b["healthy_pct"],
                    gross_losses_saved=100 * (b["lost"] - a["lost"]) / len(d),
                    extra_rescues=100 * (a["rescued"] - b["rescued"]) / len(d),
                    change_real=a["push_change"],
                    extra_change=a["push_change"] - b["push_change"],
                    extra_goal_component=a["goal_component"] - b["goal_component"],
                    progress_saved=(b["clean_progress"] - b["fault_progress"])
                    - (a["clean_progress"] - a["fault_progress"]),
                )
            )
    return arm_rows, contrasts, files


def main():
    arms, contrasts, files = summarize()
    dest = RESULTS / "results"
    dest.mkdir(exist_ok=True)
    write_csv(dest / "by_seed_and_arm.csv", arms)
    write_csv(dest / "paired_differences.csv", contrasts)
    totals, effects = {}, {}
    for onset in ONSETS:
        for role in ROLES:
            group = [r for r in arms if r["onset"] == onset and r["role"] == role]
            totals[onset, role] = {
                k: mean(r[k] for r in group) for k in group[0] if k not in ("role", "seed", "onset")
            }
        rows = [r for r in contrasts if r["onset"] == onset]
        for k in rows[0]:
            if k not in ("seed", "onset"):
                effects[onset, k] = interval([r[k] for r in rows])
    write_csv(
        dest / "intervals.csv",
        [dict(onset=t, metric=k, mean=x, lower95=l, upper95=h) for (t, k), (x, l, h) in effects.items()],
    )

    def fmt(t, k, n):
        m, l, h = effects[t, k]
        return f"{m:+.{n}f} ({l:+.{n}f} to {h:+.{n}f})"

    lines = [
        "# Do the teacher’s explicit fault hints improve the local student’s response?",
        "",
        "Both local students learn from the same frozen teachers. During labeling one teacher input carries "
        "the true active fault type and side; the control replaces all four values with zeros. Both "
        "training pipelines keep the same actual fault schedule and loss weighting. The five pairs "
        "each received 600,000 new transitions from the same nominal initialization. All students act on "
        "their own local observations and receive no hints during testing.",
        "",
        "## Does the real-hint student lose fewer deliveries?",
        "",
        "| Fault start | Teacher hints | Healthy delivery | Faulted delivery | Net penalty (points) |",
        "|---:|---|---:|---:|---:|",
    ]
    for t, role in product(ONSETS, ROLES):
        r = totals[t, role]
        lines.append(
            f"| {t} | {role} | {r['healthy_pct']:.2f}% | {r['fault_pct']:.2f}% | {r['penalty_pp']:.2f} |"
        )
    lines += [
        "",
        "A positive penalty saved means the real-hint student lost fewer deliveries when the fault "
        "was switched on. Each healthy/fault pair started from identical simulator state with the same "
        "selected robot. Action 0 is primary. For action 75 a common nominal policy controlled the team "
        "up to the switch; each student took control in both branches at that point.",
        "",
        "| Start | Penalty saved, pp (95% CI) | Faulted delivery gain, pp (95% CI) | "
        "Healthy delivery gain, pp (95% CI) | Crate progress saved, simulator units (95% CI) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for t in ONSETS:
        lines.append(
            f"| {t} | {fmt(t, 'penalty_saved', 2)} | {fmt(t, 'faulted_gain', 2)} | "
            f"{fmt(t, 'healthy_gain', 2)} | {fmt(t, 'progress_saved', 4)} |"
        )
    lines += [
        "",
        "Across the 2,000 paired early-fault episodes per arm (the same 400 layouts reused across five seeds), "
        "lost means that a healthy delivery became a failure; rescued means the reverse. The delivery penalty "
        "above uses losses minus rescues.",
        "",
        "| Teacher hints | Healthy deliveries lost | Healthy failures rescued |",
        "|---|---:|---:|",
    ]
    for role in ROLES:
        source = [r for r in arms if r["onset"] == 0 and r["role"] == role]
        lines.append(f"| {role} | {sum(r['lost'] for r in source)} | {sum(r['rescued'] for r in source)} |")
    lines += [
        "",
        "## Do the three healthy robots change their pushes?",
        "",
        "A fixed nominal controller generated pairs of healthy and faulted observations. Both local "
        "students saw exactly the same pairs. We measured how much each robot’s commanded force vector "
        "changed, on the first 20 decisions after contact and before the burst ended, while both branches "
        "were still unfinished. These diagnostic commands did not drive the delivery rollouts.",
        "",
        "| Start | Real-hint command change | Masked-hint command change | Real minus masked (95% CI) | "
        "Difference along the clean goal axis (95% CI) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for t in ONSETS:
        lines.append(
            f"| {t} | {totals[t, 'real']['push_change']:.4f} | {totals[t, 'masked']['push_change']:.4f} | "
            f"{fmt(t, 'extra_change', 4)} | {fmt(t, 'extra_goal_component', 4)} |"
        )
    saved = effects[0, "penalty_saved"]
    changed = effects[0, "extra_change"]
    lines += [
        "",
        "## Interpretation",
        "",
        (
            "The paired primary interval supports a smaller delivery penalty with real hints."
            if saved[1] > 0
            else "The paired primary interval supports a larger delivery penalty with real hints."
            if saved[2] < 0
            else "The paired primary interval includes zero. This comparison does not establish that real hints reduce the delivery penalty."
        ),
        (
            "The real-hint student changed its commanded pushes more on common observations."
            if changed[1] > 0
            else "The real-hint student changed its commanded pushes less on common observations."
            if changed[2] < 0
            else "The paired response-magnitude contrast does not resolve a difference between the students."
        ),
        "Changing force under different local observations demonstrates feedback to the physical disturbance. "
        "It does not by itself show that a robot identified the failed teammate. The masked teacher still "
        "retains its training and sees the physical scene.",
        "",
        "Intervals describe variation over five matched training seeds, conditional on the same 400 new "
        "layouts per onset. The paper claim about delivery uses the early fault. Burst progress and the "
        "late switch are secondary.",
        "",
        "[Per-seed delivery, net losses, rescues and pushes](by_seed_and_arm.csv) · "
        "[Paired contrasts](paired_differences.csv) · [Intervals](intervals.csv)",
    ]
    (dest / "RESULTS.md").write_text("\n".join(lines) + "\n")
    files.extend(
        ROOT / f
        for f in (
            "HINT_ABLATION.md",
            "evaluate_hint_forks.py",
            "report_hint_forks.py",
            "train.py",
            "run_student_study.py",
            "student_distillation.py",
        )
    )
    manifest = dict(
        seeds=SEEDS,
        layouts=LAYOUTS,
        onsets=ONSETS,
        sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
