"""Compare the prespecified fault delays for matched teachers and students."""

import argparse
import csv
import statistics
from collections import defaultdict
from itertools import product

from demonstration_study import SEEDS, write_csv
from evaluate_extended_training import LAYOUTS, RESULTS
from evaluate_teacher_exposure import CASES, OOD
from report_demonstrations import interval
from run_teacher_exposure import ARMS

NAMES = [name for name, _, _ in CASES]


def outcomes(path, signatures):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    times = defaultdict(list)
    examples = set()
    for r in rows:
        key = (int(r["layout"]), int(r["scene"]), r["condition"])
        signature = r["start_hash"], int(r["affected_first"]), int(r["affected_second"])
        if signatures.setdefault(key, signature) != signature:
            raise ValueError("Starting states or affected robots differ between policies")
        if key in examples or not 1 <= int(r["delivery_step"]) <= 901:
            raise ValueError(f"Invalid record in {path}")
        examples.add(key)
        times[r["condition"]].append(int(r["delivery_step"]))
    if examples != set(product(LAYOUTS, range(200), NAMES)):
        raise ValueError(f"Incomplete layout bank in {path}")
    return {
        case: dict(
            time=statistics.mean(min(t, 900) for t in ts),
            by300=100 * sum(t <= 300 for t in ts) / len(ts),
            by600=100 * sum(t <= 600 for t in ts) / len(ts),
            unfinished=100 * sum(t > 900 for t in ts) / len(ts),
        )
        for case, ts in times.items()
    }


def budget_contrasts(scores):
    """Pair training seeds before estimating improvements for each budget and control."""
    table = {
        (r["role"], r["arm"], r["teacher_budget"], r["student_budget"], r["condition"], r["seed"]): r
        for r in scores
    }
    comparisons = []
    for arm in ARMS:
        comparisons.append(
            ("longer_teacher_own_policy", ("teacher", arm, "6m6", ""), ("teacher", arm, "3m6", ""))
        )
        for sb in ("600k", "1m2"):
            comparisons.append(
                ("longer_teacher_for_student", ("student", arm, "6m6", sb), ("student", arm, "3m6", sb))
            )
            for tb in ("3m6", "6m6"):
                comparisons.append(
                    ("tutored_vs_direct", ("student", arm, tb, sb), ("direct", "direct", "", sb))
                )
        for tb in ("3m6", "6m6"):
            comparisons.append(("longer_student", ("student", arm, tb, "1m2"), ("student", arm, tb, "600k")))
    comparisons.append(("longer_direct", ("direct", "direct", "", "1m2"), ("direct", "direct", "", "600k")))
    result = []
    for comparison, target, reference in comparisons:
        for condition in [*NAMES, "hard_average"]:
            for metric, sign in (("time", -1), ("delay", -1), ("by300", 1), ("by600", 1), ("unfinished", -1)):
                values = [
                    sign
                    * (
                        table[(*target, condition, seed)][metric]
                        - table[(*reference, condition, seed)][metric]
                    )
                    for seed in SEEDS
                ]
                avg, low, high = interval(values)
                result.append(
                    dict(
                        comparison=comparison,
                        role=target[0],
                        arm=target[1],
                        teacher_budget=target[2],
                        student_budget=target[3],
                        condition=condition,
                        metric=metric,
                        gain=avg,
                        lower95=low,
                        upper95=high,
                    )
                )
    return result


def report(primary_only):
    signatures, scores, pairs = {}, [], {}
    groups = (
        [("student", "6m6", "1m2")]
        if primary_only
        else [
            *product(["student"], ["6m6", "3m6"], ["1m2", "600k"]),
            ("teacher", "6m6", ""),
            ("teacher", "3m6", ""),
            ("direct", "", "1m2"),
            ("direct", "", "600k"),
        ]
    )
    for role, tb, sb in groups:
        for seed in SEEDS:
            by_arm = {}
            for arm in ("direct",) if role == "direct" else ARMS:
                if role == "teacher":
                    stem = f"{arm}_teacher_s{seed}"
                    ck = "policy" if tb == "6m6" else "policy_480000"
                else:
                    stem = f"direct_student_s{seed}" if role == "direct" else f"{arm}_student_{tb}_s{seed}"
                    ck = "policy" if sb == "1m2" else "policy_600000"
                metrics = outcomes(RESULTS / f"{stem}_{ck}.csv", signatures)
                metrics["hard_average"] = {
                    k: statistics.mean(metrics[c][k] for c in OOD) for k in metrics["healthy"]
                }
                for case, values in metrics.items():
                    values["delay"] = values["time"] - metrics["healthy"]["time"]
                    scores.append(
                        dict(
                            role=role,
                            teacher_budget=tb,
                            student_budget=sb,
                            seed=seed,
                            arm=arm,
                            condition=case,
                            **values,
                        )
                    )
                by_arm[arm] = metrics
            if role != "direct":
                a, b = (by_arm[arm]["hard_average"] for arm in ARMS)
                pairs[role, tb, sb, seed] = [a[k] - b[k] for k in ("delay", "time")]
    effects = []
    for role, tb, sb in groups:
        if role == "direct":
            continue
        for idx, metric in enumerate(("fault_delay_saved", "faulted_time_saved")):
            vals = [pairs[role, tb, sb, s][idx] for s in SEEDS]
            avg, lo, hi = interval(vals)
            effects.append(
                dict(
                    role=role,
                    teacher_budget=tb,
                    student_budget=sb,
                    metric=metric,
                    mean=avg,
                    lower95=lo,
                    upper95=hi,
                )
            )
    if not primary_only:
        vals = [pairs["student", "6m6", "1m2", s][0] - pairs["student", "3m6", "1m2", s][0] for s in SEEDS]
        avg, lo, hi = interval(vals)
        effects.append(
            dict(
                role="student",
                teacher_budget="6m6 minus 3m6",
                student_budget="1m2",
                metric="additional_delay_saved",
                mean=avg,
                lower95=lo,
                upper95=hi,
            )
        )
    prefix = "primary" if primary_only else "full"
    write_csv(RESULTS / f"{prefix}_scores.csv", scores)
    write_csv(RESULTS / f"{prefix}_effects.csv", effects)
    if not primary_only:
        write_csv(RESULTS / "budget_and_direct_contrasts.csv", budget_contrasts(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-only", action="store_true")
    report(parser.parse_args().primary_only)
