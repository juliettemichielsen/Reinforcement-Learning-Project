"""Check paired layouts and training provenance, then report the fixed delivery contrasts."""

import json
from itertools import product
from statistics import mean

from experiments.protocol import EPISODES, HORIZON, PARENTS, ROOT, SEEDS, interval, read_csv, write_csv
from experiments.teacher_exposure.evaluate import CASES, LAYOUTS, OOD, affected_robots
from transport.maneuver_demos import load_demonstrations
from experiments.students.train import NOMINAL
from experiments.teacher_exposure.train import ARMS, OUTPUT
from experiments.training import relative, sha, validate

NAMES = [case[0] for case in CASES]
ROLES = ("teacher", "student")


def load_config(run):
    return json.loads((run / "config.json").read_text())


def verify_settings(seed):
    parents = [OUTPUT / f"healthy_parent_s{seed}", PARENTS / f"type_side_s{seed}"]
    teachers = [OUTPUT / f"{arm}_teacher_s{seed}" for arm in ARMS]
    students = [OUTPUT / f"{arm}_student_s{seed}" for arm in ARMS]
    bank = OUTPUT / f"healthy_examples_s{seed}.pt"
    examples = load_demonstrations(bank)
    if not examples["healthy_bank"] or examples["hint"].count_nonzero():
        raise ValueError("Both teachers require the same fully healthy demonstration bank")
    archives = json.loads((ROOT / "results/demonstrations/parents.json").read_text())
    if sha(parents[1] / "policy.pt") != archives[relative(parents[1] / "policy.pt")]:
        raise ValueError("Archived teacher checkpoint differs from the original study")
    files = [bank]
    for group in (parents, teachers, students):
        a, b = map(load_config, group)
        for k in ("run_name", "healthy_team", "init_actor", "distill_teacher"):
            a.pop(k, None)
            b.pop(k, None)
        if any(
            a.get(k) != b.get(k)
            for k in a.keys() | b.keys()
            if k not in ("burst_faults", "mask_teacher_hint")
        ):
            raise ValueError(f"Paired training settings differ at {group}")
        for run in group:
            files.extend([run / "policy.pt", run / "config.json"])
            if (run / "log.csv").exists():
                files.append(run / "log.csv")
    for i, (p, t, s) in enumerate(zip(parents, teachers, students)):
        common = dict(
            critic_focal=True,
            frames_per_batch=10000,
            lr=0.0001,
            num_epochs=8,
            actor_memory="off",
            obs_faults=False,
            device="cpu",
            fault_mode="balanced",
        )
        parent = dict(
            **common,
            seed=seed,
            init_nominal=str(NOMINAL),
            n_iters=300,
            fault_hint="type_side",
            critic_faults=True,
        )
        if i == 0:
            validate(p, dict(**parent, healthy_team=True), True)
        elif any(load_config(p).get(k) != v for k, v in parent.items()):
            raise ValueError(f"Unexpected original fault teacher config at {p}")
        validate(
            t,
            dict(
                **common,
                seed=10000 + seed,
                fault_hint="type_side",
                n_iters=48,
                init_actor=relative(p / "policy.pt"),
                demonstrations=relative(bank),
                healthy_team=(i == 0),
                critic_faults=True,
            ),
            i == 0,
        )
        validate(
            s,
            dict(
                **common,
                seed=40000 + seed,
                n_iters=60,
                init_actor=str(NOMINAL),
                fault_hint=None,
                critic_faults=False,
                healthy_team=False,
                burst_faults=True,
                distill_teacher=relative(t),
                mask_teacher_hint=True,
            ),
            False,
        )
    return files, int(examples["healthy"].sum())


def read_holdout(run, seed, arm, role, layouts):
    rows = read_csv(run / "holdout.csv")
    expected = set(product(NAMES, LAYOUTS, range(EPISODES)))
    seen = set()
    wins = dict.fromkeys(NAMES, 0)
    digest = sha(run / "policy.pt")
    victims = {layout: affected_robots(layout).tolist() for layout in LAYOUTS}
    for row in rows:
        case, layout, scene = key = row["condition"], int(row["layout"]), int(row["scene"])
        step = int(row["delivery_step"])
        if key in seen or key not in expected or not 1 <= step <= HORIZON + 1:
            raise ValueError(f"Unexpected holdout episode at {run}")
        seen.add(key)
        if (row["actor_hash"], row["role"], row["arm"], int(row["seed"])) != (digest, role, arm, seed):
            raise ValueError(f"Holdout does not match the requested checkpoint at {run}")
        if layouts.setdefault(layout, row["start_hash"]) != row["start_hash"]:
            raise ValueError("Conditions did not use identical initial layouts")
        first, second = victims[layout][scene]
        actual = int(row["affected_first"]), int(row["affected_second"])
        wanted = first if case != "healthy" else -1, second if case == "double_75" else -1
        if actual != wanted:
            raise ValueError("Unmatched affected robots")
        wins[case] += step <= HORIZON
    if seen != expected:
        raise ValueError(f"Missing holdout outcomes at {run}")
    return {k: 100 * n / (len(LAYOUTS) * EPISODES) for k, n in wins.items()}


def write_report(dest, rates, summaries):
    labels = {
        "healthy": "All four robots healthy",
        "single_75": "One affected, 75 actions",
        "single_150": "One affected, 150 actions",
        "double_75": "Two affected, 75 actions",
        "ood_mean": "Average of the two unseen schedules",
    }
    lines = [
        "# Does a teacher need to experience failures?",
        "",
        "Each final policy ran on the same 400 new layouts. Delivery means the crate "
        "reached its goal within 300 actions. Students had only local observations. "
        "Both teachers gave action targets with their fault hints off.",
        "",
    ]
    for role in ("student", "teacher"):
        lines += [
            f"## {role.capitalize()} delivery",
            "",
            "| Test | Healthy-trained teacher | Fault-trained teacher | Difference in points (95% interval) |",
            "|---|---:|---:|---:|",
        ]
        for case in labels:
            vals = [
                mean(
                    r["delivery_pct"]
                    for r in rates
                    if (r["condition"], r["role"], r["arm"]) == (case, role, arm)
                )
                for arm in ARMS
            ]
            result = next(
                r
                for r in summaries
                if (r["role"], r["condition"], r["metric"]) == (role, case, "delivery_gain_pp")
            )
            lines.append(
                f"| {labels[case]} | {vals[0]:.2f}% | {vals[1]:.2f}% | "
                f"{result['mean']:+.2f} ({result['lower95']:+.2f} to {result['upper95']:+.2f}) |"
            )
        effect = next(
            r
            for r in summaries
            if (r["role"], r["condition"], r["metric"]) == (role, "ood_mean", "drop_reduction_pp")
        )
        drops = [
            mean(
                r["drop_pp"]
                for r in rates
                if (r["condition"], r["role"], r["arm"]) == ("ood_mean", role, arm)
            )
            for arm in ARMS
        ]
        lines += [
            "",
            f"Switching from healthy teams to the two unseen schedules cost {drops[0]:.2f} "
            f"delivery points in the healthy-trained arm and {drops[1]:.2f} in the fault-trained arm. "
            f"The estimated reduction in this drop was {effect['mean']:+.2f} points "
            f"(95% interval {effect['lower95']:+.2f} to {effect['upper95']:+.2f}).",
            "",
        ]
    lines += [
        "## Scope",
        "",
        "The primary comparison is the student's reduction in delivery drop. "
        "Each interval uses five paired training seeds on this fixed layout bank. Both students practiced "
        "with failures. Both teachers saw the same healthy pushing demonstrations. Only the "
        "fault-trained teacher experienced failures and their accompanying information during PPO. "
        "The holdout changes the number or duration of opposing drives in this simulator.",
        "",
    ]
    (dest / "RESULTS.md").write_text("\n".join(lines))


def main():
    rates, differences, files, counts, layouts = [], [], [ROOT / NOMINAL], {}, {}
    for seed in SEEDS:
        sources, counts[seed] = verify_settings(seed)
        files.extend(sources)
        for role in ROLES:
            group = {}
            for arm in ARMS:
                run = OUTPUT / f"{arm}_{role}_s{seed}"
                files.append(run / "holdout.csv")
                delivery = read_holdout(run, seed, arm, role, layouts)
                delivery["ood_mean"] = mean(delivery[k] for k in OOD)
                group[arm] = delivery
                rates.extend(
                    dict(
                        seed=seed,
                        role=role,
                        arm=arm,
                        condition=k,
                        delivery_pct=v,
                        drop_pp=delivery["healthy"] - v,
                    )
                    for k, v in delivery.items()
                )
            healthy, exposed = [group[arm] for arm in ARMS]
            for k in healthy:
                gain = exposed[k] - healthy[k]
                differences.append(
                    dict(
                        seed=seed,
                        role=role,
                        condition=k,
                        delivery_gain_pp=gain,
                        drop_reduction_pp=gain - (exposed["healthy"] - healthy["healthy"]),
                    )
                )
    if len(set(layouts.values())) != len(LAYOUTS):
        raise ValueError("Expected distinct layout batches")
    summaries = []
    for role, case in product(ROLES, (*NAMES, "ood_mean")):
        pair = [r for r in differences if r["role"] == role and r["condition"] == case]
        for metric in ("delivery_gain_pp", "drop_reduction_pp"):
            avg, lo, hi = interval([r[metric] for r in pair])
            summaries.append(dict(role=role, condition=case, metric=metric, mean=avg, lower95=lo, upper95=hi))
    dest = OUTPUT / "results"
    dest.mkdir(exist_ok=True)
    write_csv(dest / "rates_by_seed.csv", rates)
    write_csv(dest / "paired_by_seed.csv", differences)
    write_csv(dest / "intervals.csv", summaries)
    files.extend(
        ROOT / f
        for f in (
            "transport/train.py",
            "transport/position_teacher.py",
            "transport/maneuver_demos.py",
            "experiments/teacher_exposure/train.py",
            "experiments/teacher_exposure/evaluate.py",
            "experiments/teacher_exposure/report.py",
            "experiments/teacher_exposure/README.md",
            "transport/student_distillation.py",
            "transport/faulty_transport.py",
            "transport/teacher_rollout.py",
            "experiments/hint_ablation/evaluate.py",
            "transport/watch.py",
            "transport/actor_memory.py",
            "experiments/protocol.py",
            "experiments/demonstrations/report.py",
        )
    )
    (dest / "manifest.json").write_text(
        json.dumps(
            dict(
                layout_hashes=layouts,
                healthy_demo_action_counts=counts,
                sha256={relative(p): sha(p) for p in files},
            ),
            indent=2,
        )
        + "\n"
    )
    write_report(dest, rates, summaries)
    for row in summaries:
        if row["condition"] == "ood_mean":
            print(row)


if __name__ == "__main__":
    main()
