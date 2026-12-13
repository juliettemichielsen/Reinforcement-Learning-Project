"""Generate the final curriculum V2 research report."""

from pathlib import Path
import pandas as pd

ROOT = Path("results/dataset_curriculum_v2")

overall = pd.read_csv(ROOT / "overall.csv")
aggregate = pd.read_csv(ROOT / "aggregate.csv")
effects = pd.read_csv(ROOT / "all_statistical_comparisons.csv")

ARMS = ["natural", "matched", "forward", "reverse", "optimized"]

primary = effects[effects.primary].iloc[0]
teams = effects[effects.scope == "team_size"]
significant = effects[effects.significant_holm]


def table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")

    return "\n".join(lines)


report = [
    "# Dataset Curriculum Learning V2: Final Results",
    "",
    "## Executive summary",
    "",
    "The proposed optimized forward curriculum did not significantly "
    "outperform exposure-matched randomized training. None of the "
    "curriculum comparisons survived multiple-comparison correction.",
    "",
    "Eight-robot teams exhibited substantially smaller fault-induced "
    "success penalties, lower capped delivery times, and higher "
    "held-out faulty mission success than four-robot teams.",
    "",
    "These exploratory team-size effects remained statistically "
    "significant after correction across 215 secondary comparisons.",
    "",
    "## Experimental scale",
    "",
    table(
        ["Component", "Total"],
        [
            ["Training methods", 5],
            ["Robot configurations", 2],
            ["Training seeds", 7],
            ["Trained policies", 70],
            ["Training rounds", "14,000"],
            ["Training frames", "138,600,000"],
            ["Intermediate checkpoints", 280],
            ["Evaluation jobs", 140],
            ["Test evaluation episodes", "103,600"],
            ["Held-out episodes including controls", "89,600"],
            ["Total evaluation episodes", "193,200"],
            ["Approximate runtime", "29h 35m"],
        ],
    ),
    "",
    "## Experimental integrity",
    "",
    "All 70 training configurations, 14 paired seed/team-size "
    "groups, 140 evaluation jobs and 210 completion markers passed "
    "the experimental integrity audit.",
    "",
    "All controlled methods used exactly 75 faulty training rounds "
    "out of 200, with identical mission occurrences and simulation "
    "seeds within each paired group.",
    "",
    "Natural training used 91.143% faulty missions on average.",
    "",
    "## Overall performance",
    "",
]

rows = []

for arm in ARMS:
    t = overall[
        (overall.split == "test") & (overall.arm == arm)
    ].iloc[0]

    h = overall[
        (overall.split == "heldout") & (overall.arm == arm)
    ].iloc[0]

    rows.append([
        arm.title(),
        f"{t.success_pct:.2f}%",
        f"{t.faulty_pct:.2f}%",
        f"{t.healthy_pct:.2f}%",
        f"{h.faulty_pct:.2f}%",
        f"{t.faulty_capped_steps:.2f}",
    ])

report.extend([
    table(
        [
            "Method",
            "Augmented test success",
            "Faulty test success",
            "Healthy test success",
            "Held-out faulty success",
            "Faulty test capped steps",
        ],
        rows,
    ),
    "",
    "Overall test success includes automatically added healthy "
    "controls and is not an estimate under the original database "
    "mission distribution.",
    "",
    "![Test performance](figures/02_test_success.png)",
    "",
    "![Held-out performance](figures/03_heldout_success.png)",
    "",
    "## Primary hypothesis",
    "",
    "Optimized versus matched randomized training on faulty test "
    "mission success, equally weighted across team sizes.",
    "",
    table(
        ["Statistic", "Result"],
        [
            ["Paired seeds", int(primary.n_seeds)],
            ["Mean difference (pp)", f"{primary.mean_difference:+.4f}"],
            ["95% CI",
             f"[{primary.ci_low:.4f}, {primary.ci_high:.4f}]"],
            ["p-value", f"{primary.p_value:.6f}"],
            ["Cohen's dz", f"{primary.cohens_dz:.4f}"],
        ],
    ),
    "",
    "The primary hypothesis was not supported. The point estimate "
    "favors matched randomized training, but the confidence interval "
    "includes zero. This does not establish equivalence.",
    "",
    "![Curriculum effects](figures/07_curriculum_effects.png)",
    "",
    "## Team-size effects",
    "",
])

rows = []

for _, r in teams.iterrows():
    rows.append([
        r.split,
        r.metric,
        f"{r.mean_difference:+.3f}",
        f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]",
        f"{r.p_value:.6g}",
        f"{r.p_holm:.6g}",
        "Yes" if r.significant_holm else "No",
    ])

report.extend([
    table(
        [
            "Split", "Metric", "8 minus 4 robots",
            "95% CI", "Raw p", "Holm p", "Significant",
        ],
        rows,
    ),
    "",
    "Five of six pooled team-size comparisons survived correction. "
    "The test faulty-success difference was significant before "
    "correction but not afterward.",
    "",
    "![Team-size effects](figures/08_team_size_effects.png)",
    "",
    "![Fault penalty](figures/04_test_fault_penalty.png)",
    "",
    "## Multiple-comparison correction",
    "",
    table(
        ["Category", "Count"],
        [
            ["Total comparisons", len(effects)],
            ["Primary comparisons", int(effects.primary.sum())],
            ["Exploratory comparisons", int((~effects.primary).sum())],
            ["Unadjusted significant",
             int(effects.significant_raw.sum())],
            ["Holm significant",
             int(effects.significant_holm.sum())],
            ["Bonferroni significant",
             int(effects.significant_bonferroni.sum())],
        ],
    ),
    "",
    "All 15 Holm-significant comparisons concern team size.",
    "",
    "## Training dynamics",
    "",
    "![Training schedules](figures/01_curriculum_schedules.png)",
    "",
    "![Training dynamics](figures/09_training_dynamics.png)",
    "",
    "Training curves describe optimization on changing mission "
    "distributions. They are not independent validation curves "
    "and do not establish underfitting or overfitting.",
    "",
    "## Limitations",
    "",
    "- The primary curriculum comparison was nonsignificant.",
    "- Seven paired seeds limit sensitivity to small effects.",
    "- Secondary comparisons are exploratory.",
    "- Prior experiments informed environment and schedule selection.",
    "- Team-size effects cannot isolate redundancy from other "
    "changes associated with team size.",
    "- Evaluation missions are fixed; inference across training "
    "seeds does not quantify uncertainty across all possible missions.",
    "- Confidence intervals are ordinary, unadjusted 95% intervals.",
    "- Assigned faults do not necessarily activate.",
    "- Overall test success includes added healthy controls.",
    "",
    "## Conclusion",
    "",
    "Under the tested fixed training budget, gradually increasing "
    "fault exposure did not reliably improve multi-robot fault "
    "tolerance relative to randomized training. Reverse curriculum "
    "performed better than forward curriculum numerically, but "
    "did not demonstrate corrected statistical superiority.",
    "",
    "Larger robot teams showed substantially more consistent "
    "robustness benefits. These results support further investigation "
    "of team size and redundancy as fault-tolerance mechanisms.",
    "",
    "## Reproducibility",
    "",
    "- [Experiment README](../../experiments/dataset_curriculum_v2/README.md)",
    "- [Per-seed metrics](per_seed_metrics.csv)",
    "- [Aggregate results](aggregate.csv)",
    "- [Overall results](overall.csv)",
    "- [All statistical comparisons](all_statistical_comparisons.csv)",
    "- [Paired seed differences](paired_seed_differences.csv)",
    "- [Training fault exposure](training_fault_exposure.csv)",
    "- [Figures](figures/)",
])

(ROOT / "RESULTS.md").write_text("\n".join(report) + "\n")

print("Final report generated:", ROOT / "RESULTS.md")
