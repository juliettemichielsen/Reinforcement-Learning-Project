"""Explore distance-dependent fault delay using fingerprint-verified archived layouts."""
import csv
import io
from collections import defaultdict
from statistics import mean
from zipfile import ZipFile

from experiments.hint_ablation.evaluate import Branch
from experiments.protocol import ROOT, SEEDS, interval, write_csv
from experiments.teacher_exposure.evaluate import CASES, OOD
from experiments.extended_training.evaluate import LAYOUTS

ARMS = ("healthy_teacher", "exposed_teacher", "healthy_student_6m6",
        "exposed_student_6m6", "direct_student")


def main():
    groups = {}
    hashes = {}
    scenes = []
    for layout in LAYOUTS:
        batch = Branch(layout, 900)
        hashes[layout] = batch.fingerprint()
        distances = batch.current_distance().tolist()
        ordered = sorted(range(len(distances)), key=lambda i: (distances[i], i))
        for rank, i in enumerate(ordered):
            group = "near" if rank < len(ordered) // 2 else "far"
            groups[layout, i] = group
            scenes.append(dict(layout=layout, scene=i, group=group, distance=distances[i]))
    out = ROOT / "results/task_difficulty/distance"
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    seed_rows = []
    with ZipFile(ROOT / "results/extended_training/episodes.zip") as archive:
        for seed in SEEDS:
            for arm in ARMS:
                values = defaultdict(list)
                seen = set()
                with archive.open(f"{arm}_s{seed}_policy.csv") as stream:
                    for row in csv.DictReader(io.TextIOWrapper(stream)):
                        layout, i = int(row["layout"]), int(row["scene"])
                        condition = row["condition"]
                        key = layout, i, condition
                        if key in seen or row["start_hash"] != hashes[layout]:
                            raise ValueError(f"Duplicated or mismatched archived scene: {key}")
                        seen.add(key)
                        values[groups[layout, i], condition].append(int(row["delivery_step"]))
                if seen != {(l, i, c) for l, i in groups for c, _, _ in CASES}:
                    raise ValueError("Incomplete or unexpected scene bank")
                for group in ("near", "far"):
                    clean = values[group, "healthy"]
                    hard = [t for c in OOD for t in values[group, c]]
                    delay = mean(min(t, 900) for t in hard) - mean(min(t, 900) for t in clean)
                    scores[seed, arm, group] = delay
                    seed_rows.append(dict(seed=seed, arm=arm, group=group, delay=delay,
                                          healthy_by300=100 * mean(t <= 300 for t in clean),
                                          fault_by300=100 * mean(t <= 300 for t in hard)))
    contrasts = []
    for role in ("teacher", "student_6m6"):
        gains = {}
        for group in ("near", "far"):
            gains[group] = [scores[s, "healthy_" + role, group] -
                            scores[s, "exposed_" + role, group] for s in SEEDS]
        gains["far_minus_near"] = [f - n for f, n in zip(gains["far"], gains["near"], strict=True)]
        for group, vals in gains.items():
            avg, lo, hi = interval(vals)
            contrasts.append(dict(role=role, group=group, actions_saved=avg, low95=lo, high95=hi))
            print(f"{role:12} {group:14} {avg:6.1f} [{lo:.1f}, {hi:.1f}]")
    write_csv(out / "layouts.csv", scenes)
    write_csv(out / "by_seed.csv", seed_rows)
    write_csv(out / "contrasts.csv", contrasts)


if __name__ == "__main__":
    main()
