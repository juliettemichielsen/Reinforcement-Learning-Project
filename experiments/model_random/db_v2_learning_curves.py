"""Plot corrected-database training logs for Sections 7 and 8."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from experiments.model_random.geometry_analysis import DB_V2_MANIFEST_SHA256, DB_V2_SEEDS

ARMS = {"control": "#64748b", "jitter": "#247899", "persistent": "#008b6a"}
GEOMETRIES = {"open": "Open floor", "doorway": "Doorway", "corner": "Corner"}
SEEDS = DB_V2_SEEDS


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def logs(runs, section, env, arm, seed, manifest, missions, digest):
    name = f"random_{arm}_s{seed}" if section == 7 else f"geo_v2_{env}_{arm}_s{seed}"
    folder = runs / name
    rounds = 200 if section == 7 else 100
    step = 10_000 if env == "corner" else 9_900
    cfg = json.loads((folder / "config.json").read_text())
    arm_field = "model_random_arm" if section == 7 else "geometry_noise_arm"
    expected = dict(seed=seed, n_iters=rounds, frames_per_batch=step, entropy_coef=.003,
                    n_agents=4, dataset_env=env, **{arm_field: arm})
    wrong = [key for key, value in expected.items() if cfg.get(key) != value]
    initializer = cfg.get("init_actor")
    if section == 7 and initializer is not None:
        wrong.append("init_actor")
    if section == 8:
        first = f"db_v2_{env}_r4_s{seed}"
        if not initializer or Path(initializer).parts[-2:] != (first, "policy.pt"):
            wrong.append("init_actor")
        if cfg.get("manifest_sha256") != digest:
            wrong.append("manifest_sha256")
    if wrong:
        raise ValueError(f"{folder}: unexpected config values for {', '.join(wrong)}")

    rows = read_csv(folder / "log.csv")
    frames = [int(row["frames"]) for row in rows]
    if (frames != list(range(step, (rounds + 1) * step, step)) or
            [int(row["iter"]) for row in rows] != list(range(rounds))):
        raise ValueError(f"{folder}: expected {rounds} complete, ordered rounds")
    for row in rows:
        if row["mission"] not in missions[env]:
            raise ValueError(f"{folder}: {row['mission']} is outside the train bank in {manifest}")
    success = np.array([float(row["success_rate"]) for row in rows])
    if not np.isfinite(success).all() or np.any((success < 0) | (success > 1)):
        raise ValueError(f"{folder}: missing or invalid success rate")
    return np.array(frames), 100 * success, [row["mission"] for row in rows]


def plot_section(args, section, envs, missions, digest):
    grouped = {}
    for env in envs:
        for s in SEEDS:
            runs = [logs(args.runs, section, env, arm, s, args.manifest, missions, digest)
                    for arm in ARMS]
            if any(run[2] != runs[0][2] for run in runs[1:]):
                raise ValueError(f"Section {section}, {env}, seed {s}: training mission schedules differ")
            for arm, (frames, rates, _) in zip(ARMS, runs):
                grouped.setdefault((env, arm), []).append((frames, rates))

    fig, axes = plt.subplots(1, len(envs), figsize=(5.0 + 2.5 * len(envs), 4.1),
                             sharey=True, squeeze=False, layout="constrained")
    axes[0, 0].set_ylabel("On-policy training delivery (%)")
    summary = []
    for env, ax in zip(envs, axes[0]):
        for arm, color in ARMS.items():
            data = grouped[env, arm]
            x = data[0][0] / 1_000_000
            rates = np.stack([y for _, y in data])
            display = np.lib.stride_tricks.sliding_window_view(rates, 10, axis=1).mean(axis=2)
            center, sd = display.mean(axis=0), display.std(axis=0, ddof=1)
            ax.fill_between(x[9:], np.maximum(0, center-sd), np.minimum(100, center+sd),
                            color=color, alpha=.13, linewidth=0)
            ax.plot(x[9:], center, color=color, lw=2, label=arm.capitalize())
            final = rates[:, -10:].mean(axis=1)
            delta = final - rates[:, -20:-10].mean(axis=1)
            row = dict(geometry=env, arm=arm, training_seeds=len(SEEDS),
                       frames=int(data[0][0][-1]), first_10_pct=rates[:, :10].mean(),
                       final_10_pct=final.mean(), final_10_sd_pp=final.std(ddof=1),
                       final_minus_previous_10_pp=delta.mean())
            row.update({f"final_10_s{s}_pct": value for s, value in zip(SEEDS, final)})
            summary.append(row)
        ax.set_title(GEOMETRIES[env], loc="left")
        ax.set_xlabel("Environment frames (millions)" if section == 7
                      else "Additional frames (millions)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="upper left", frameon=False)
    title, subtitle = {
        7: ("Open-floor learning under directional noise", "Trained from scratch"),
        8: ("Geometry-aware MAPPO fine-tuning", "Initialized from geometry-specific MAPPO checkpoints"),
    }[section]

    fig.get_layout_engine().set(rect=(0, 0, 1, 0.88))
    fig.suptitle(title, y=0.98, fontsize=14, fontweight="semibold")
    fig.text(
        0.5, 0.92, subtitle,
        ha="center", va="top", fontsize=9, color="#475569",
    )
    root = args.section7_out if section == 7 else args.section8_out
    root.mkdir(parents=True, exist_ok=True)
    fig.savefig(root / "learning_curves.png", dpi=180)
    plt.close(fig)
    with (root / "learning_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved {root / 'learning_curves.png'} and learning_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("7", "8", "both"), default="both")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--manifest", type=Path, default=Path("results/database/manifest.csv"))
    parser.add_argument("--section7-out", type=Path,
                        default=Path("results/model_random/training/db_v2_test/analysis"))
    parser.add_argument("--section8-out", type=Path,
                        default=Path("results/model_random/geometry_noise/db_v2_test/analysis"))
    args = parser.parse_args()
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if digest != DB_V2_MANIFEST_SHA256:
        parser.error("The manifest differs from the corrected DB-v2 benchmark.")
    rows = read_csv(args.manifest)
    missions = {env: {r["id"] for r in rows if r["env"] == env and
                 r["split"] == "train" and r["robots"] == "4"} for env in GEOMETRIES}
    for section, envs in ((7, ("open",)), (8, tuple(GEOMETRIES))):
        if args.section in (str(section), "both"):
            try:
                plot_section(args, section, envs, missions, digest)
            except (FileNotFoundError, ValueError, KeyError) as error:
                parser.error(str(error))


if __name__ == "__main__":
    main()
