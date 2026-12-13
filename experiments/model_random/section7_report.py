"""Report the corrected four-robot open-floor MAPPO evaluation."""

import argparse
import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path("results/model_random/training/db_v2_test")
ARMS = ("control", "jitter", "persistent")
SEEDS = (0, 1, 2)
STAGES = ("approach", "contact", "transport50", "goal80")
LABELS = dict(zip(STAGES, ("Approach", "First crate contact", "50% progress", "80% progress")))
NOMINAL = ("healthy", "0", "1")
CONDITIONS = [NOMINAL, *product(STAGES, ("45", "90"), ("1", "15", "75"))]
BACKGROUNDS = ("action=0.00;state=0.00", "action=0.10;state=0.02")


def read_summary(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = {(r["who"], r["stage"], r["angle"], r["hold"], r["noise"]): r for r in rows}
    expected = {
        (f"random_{arm}_s{seed}", *condition, background)
        for arm, seed, condition, background in product(ARMS, SEEDS, CONDITIONS, BACKGROUNDS)
    }
    if len(rows) != len(summary) or summary.keys() != expected:
        raise ValueError("Expected one summary row per policy, angular condition, and background.")
    if any(int(row["episodes"]) != 100 for row in rows):
        raise ValueError("Expected 100 rollouts per summary row.")
    return summary


def per_seed(summary, arm, conditions, metric="success_pct"):
    return [
        mean(
            float(summary[f"random_{arm}_s{seed}", *condition, background][metric])
            for condition, background in product(conditions, BACKGROUNDS)
        )
        for seed in SEEDS
    ]


def interval(values):
    midpoint = mean(values)
    half_width = 4.3026527297 * stdev(values) / math.sqrt(len(SEEDS))
    return midpoint, midpoint - half_width, midpoint + half_width


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(output, nominal, angular, contrasts):
    ink, muted, grid = "#162b3a", "#4c6375", "#dce5eb"
    blue, green = "#2c5d86", "#008176"
    fig, (delivery, paired) = plt.subplots(
        1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": (1, 1.12)}
    )
    fig.subplots_adjust(left=.074, right=.965, top=.735, bottom=.263, wspace=.43)
    fig.text(.074, .946, "Delivery under directional actuator noise", fontsize=23, weight="bold", color=ink)
    fig.text(.074, .878, "Four-robot open floor  ·  Corrected mission database  ·  Three matched training seeds",
             fontsize=11.5, color=muted)
    for ax, title, subtitle in (
        (delivery, "Delivery by action 300", "Small marks show individual training seeds."),
        (paired, "Paired differences vs. control", "Means and exploratory 95% t intervals across seeds."),
    ):
        ax.text(0, 1.13, title, fontsize=14, weight="bold", color=ink, transform=ax.transAxes)
        ax.text(0, 1.05, subtitle, fontsize=10, color=muted, transform=ax.transAxes)
        ax.tick_params(length=0, colors=muted)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.set_axisbelow(True)

    delivery.yaxis.grid(color=grid)
    delivery.set_ylabel("Delivery (%)")
    delivery.set_ylim(0, min(104, max(35, max(max(values) for values in (*nominal.values(), *angular.values())) + 5)))
    delivery.set_xlim(-.48, 2.48)
    delivery.set_xticks(range(3), [arm.title() for arm in ARMS])
    for index, arm in enumerate(ARMS):
        left, right = index - .14, index + .14
        for clean, noisy in zip(nominal[arm], angular[arm]):
            delivery.plot((left, right), (clean, noisy), color="#adbfcb", lw=1.15)
        for x, values, color, marker, offset, align in (
            (left, nominal[arm], blue, "o", -.09, "right"),
            (right, angular[arm], green, "D", .09, "left"),
        ):
            delivery.scatter([x] * len(SEEDS), values, color=color, alpha=.52, s=28, marker=marker, linewidths=0)
            delivery.scatter(x, mean(values), color=color, s=83, marker=marker, edgecolors="white", zorder=4)
            delivery.text(x + offset, mean(values), f"{mean(values):.1f}", color=color, va="center",
                          ha=align, fontsize=9, weight="bold")
    delivery.legend(
        handles=[Line2D([], [], marker="o", ls="none", color=blue, label="No added angular noise"),
                 Line2D([], [], marker="D", ls="none", color=green, label="Angular noise")],
        loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False, fontsize=9,
    )

    paired.xaxis.grid(color=grid)
    paired.axvline(0, color="#658091", lw=1.15)
    paired.axhline(1.51, color=grid, lw=.7)
    paired.set_ylim(-.65, 3.7)
    paired.set_yticks([3, 2, .95, -.05], ["Jitter", "Persistent"] * 2)
    paired.set_xlabel("Difference (percentage points)")
    low = min(0, *(r["ci_low_pp"] for r in contrasts))
    high = max(0, *(r["ci_high_pp"] for r in contrasts))
    pad = max((high - low) * .08, 1)
    paired.set_xlim(low - pad, high + 2.3 * pad)
    for subset, positions, label, color, marker in (
        (contrasts[:2], (3, 2), "Delivery under noise", green, "D"),
        (contrasts[2:], (.95, -.05), "Reduction in delivery loss", blue, "o"),
    ):
        paired.text(low - .65 * pad, positions[0] + .37, label, fontsize=9, weight="bold", color=color)
        for row, y in zip(subset, positions):
            center = row["mean_pp"]
            paired.errorbar(center, y, xerr=center - row["ci_low_pp"], color=color, fmt=marker,
                            markersize=7, capsize=3, elinewidth=1.65, markeredgecolor="white", zorder=4)
            paired.text(high + 2.05 * pad, y, f"{center:+.2f}".replace("-", "−"), ha="right",
                        va="center", fontsize=9, weight="bold", color=color)
    fig.text(.074, .105, "Angular conditions average approach, contact and 50% progress over both angle bounds, "
             "all holds and both background noise levels.", fontsize=9, color=muted)
    fig.text(.074, .065, "Delivery loss is nominal minus angular delivery. Positive differences favor the noise-trained arm. "
             "The 80% stage is reported in the exposure table.", fontsize=9, color=muted)
    fig.savefig(output, facecolor="white", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.input / "analysis"
    summary = read_summary(args.input / "summary.csv")
    primary = [c for c in CONDITIONS if c[0] in STAGES[:3]]

    nominal = {arm: per_seed(summary, arm, [NOMINAL]) for arm in ARMS}
    angular = {arm: per_seed(summary, arm, primary) for arm in ARMS}
    loss = {arm: [h - a for h, a in zip(nominal[arm], angular[arm])] for arm in ARMS}
    contrasts = []
    for name, values, sign in (("delivery_under_noise", angular, 1), ("delivery_loss_reduction", loss, -1)):
        for arm in ARMS[1:]:
            differences = [sign * (t - c) for c, t in zip(values["control"], values[arm])]
            estimate, low, high = interval(differences)
            contrasts.append(dict(
                metric=name, treatment=arm, training_seeds=len(SEEDS),
                **{f"seed_{seed}_pp": value for seed, value in zip(SEEDS, differences)},
                mean_pp=estimate, ci_low_pp=low, ci_high_pp=high,
            ))

    exposure = []
    for stage, arm in product(STAGES, ARMS):
        cells = [row for (who, event, *_), row in summary.items()
                 if event == stage and who.startswith(f"random_{arm}_")]
        eligible = sum(int(row["eligible"]) for row in cells)
        episodes = sum(int(row["episodes"]) for row in cells)
        exposure.append(dict(stage=stage, arm=arm, exposed=eligible, episodes=episodes,
                             exposure_pct=100 * eligible / episodes))

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "matched_seed_statistics.csv", contrasts)
    write_csv(out / "stage_exposure.csv", exposure)
    figure = "section7_db_v2_directional_noise.png"
    plot(out / figure, nominal, angular, contrasts)
    report = [
        "# Database-trained MAPPO under directional actuator noise",
        "",
        "The four-robot open-floor test contains 45,000 rollouts across nine policies, four held-out missions, "
        "50 scenes per mission and 25 conditions. The independent training replicate is the seed. "
        "Comparisons pair seeds 0, 1 and 2.",
        "",
        f"![Delivery rates and paired contrasts]({figure})",
        "",
        "| Training arm | No added angular noise | Angular noise | Delivery loss (pp) |",
        "| --- | ---: | ---: | ---: |",
        *[f"| {arm.title()} | {mean(nominal[arm]):.2f}% | {mean(angular[arm]):.2f}% | {mean(loss[arm]):.2f} |"
          for arm in ARMS],
        "",
        "Angular delivery averages approach, first contact and 50% progress across both angle bounds, "
        "all three holds and both background noise levels. It includes scenes where the angular fault did not trigger.",
        "",
        "## Paired contrasts",
        "",
        "| Outcome | Arm vs. control | Mean (pp) | Exploratory 95% t interval (pp) |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in contrasts:
        outcome = row["metric"].replace("_", " ").capitalize()
        report.append(f"| {outcome} | {row['treatment'].title()} | {row['mean_pp']:+.2f} | "
                      f"[{row['ci_low_pp']:+.2f}, {row['ci_high_pp']:+.2f}] |")
    report += [
        "",
        "Delivery loss is each policy's nominal delivery rate minus its angular delivery rate. "
        "Positive contrasts favor the noise-trained arm. These intervals use three matched training seeds "
        "and carry no adjustment for multiple comparisons.",
        "",
        "## Angular fault exposure",
        "",
        "| Onset condition | Control | Jitter | Persistent |",
        "| --- | ---: | ---: | ---: |",
    ]
    for stage in STAGES:
        values = [f"{row['exposure_pct']:.1f}%" for row in exposure if row["stage"] == stage]
        report.append(f"| {LABELS[stage]} | " + " | ".join(values) + " |")
    report += ["", "[Seed-level differences](matched_seed_statistics.csv) · [Exposure counts](stage_exposure.csv)", ""]
    (out / "RESULTS.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Saved report, plot, and analysis tables to {out}")


if __name__ == "__main__":
    main()
