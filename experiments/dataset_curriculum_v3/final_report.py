"""Generate a result-dependent V3 research report."""

from pathlib import Path
import json

import pandas as pd

ROOT = Path("results/dataset_curriculum_v3")

audit = json.loads((ROOT / "audit.json").read_text())
overall = pd.read_csv(ROOT / "overall.csv")
effects = pd.read_csv(ROOT / "all_statistical_comparisons.csv")
primary = effects[effects.primary].iloc[0]

teams = effects[effects.scope == "team_size"]
curriculum = effects[
    ~effects.scope.str.startswith("team_size")
]

significant = effects[effects.significant_holm]

if primary.p_value < 0.05:
    if primary.mean_difference > 0:
        conclusion = (
            "The optimized curriculum significantly outperformed "
            "exposure-matched randomized training."
        )
    else:
        conclusion = (
            "Exposure-matched randomized training significantly "
            "outperformed the optimized curriculum."
        )
else:
    conclusion = (
        "The primary comparison did not establish a statistically "
        "reliable difference between optimized curriculum and "
        "exposure-matched randomized training. "
        "This does not establish equivalence."
    )


def code_table(df):
    return (
        "```\n"
        + df.round(4).to_string(index=False)
        + "\n```"
    )


report = [
    "# Dataset Curriculum Learning V3",
    "",
    "## Executive summary",
    "",
    conclusion,
    "",
    "## Experimental design",
    "",
    "- Five training methods: natural, matched, forward, "
    "reverse and optimized.",
    "- Doorway environments with four and eight robots.",
    "- Seven paired training seeds (201–207).",
    "- 800 training rounds per policy.",
    "- 7.92 million training frames per policy.",
    "- 20 PPO epochs per training round.",
    "- Learning rate: 0.0001.",
    "- Entropy coefficient: 0.003.",
    "- Controlled methods share mission occurrences "
    "and simulation seeds.",
    "- Controlled methods use exactly 37.5% faulty missions.",
    "- CPU training and evaluation throughout.",
    "",
    "## Experimental integrity and scale",
    "",
    "```json",
    json.dumps(audit, indent=2),
    "```",
    "",
    "## Overall performance",
    "",
    code_table(overall),
    "",
    "Overall test success includes added healthy controls.",
    "",
    "![Test performance](figures/02_test_success.png)",
    "",
    "![Held-out performance](figures/03_heldout_success.png)",
    "",
    "## Primary hypothesis",
    "",
    "Optimized minus matched faulty test success, equally "
    "weighted across robot counts within each training seed.",
    "",
    f"- Mean difference: {primary.mean_difference:+.4f} pp",
    f"- 95% CI: [{primary.ci_low:+.4f}, "
    f"{primary.ci_high:+.4f}]",
    f"- Two-sided p-value: {primary.p_value:.6f}",
    f"- Cohen's dz: {primary.cohens_dz:.4f}",
    "",
    conclusion,
    "",
    "![Curriculum effects](figures/07_curriculum_effects.png)",
    "",
    "## Multiple comparisons",
    "",
    f"- Total comparisons: {len(effects)}",
    f"- Primary comparisons: {int(effects.primary.sum())}",
    f"- Exploratory comparisons: {int((~effects.primary).sum())}",
    f"- Holm-significant comparisons: {len(significant)}",
    f"- Significant curriculum comparisons including primary: "
    f"{int(curriculum.significant_holm.sum())}",
    "",
    "## Team-size effects",
    "",
    code_table(teams[[
        "split", "metric", "mean_difference",
        "ci_low", "ci_high", "p_value", "p_holm"
    ]]),
    "",
    "![Team-size effects](figures/08_team_size_effects.png)",
    "",
    "## Training dynamics",
    "",
    "![Training schedules](figures/01_curriculum_schedules.png)",
    "",
    "![Training dynamics](figures/09_training_dynamics.png)",
    "",
]

dev_path = ROOT / "dev_checkpoint_changes.csv"

if dev_path.exists() and dev_path.stat().st_size > 1:
    dev = pd.read_csv(dev_path)

    if not dev.empty:
        late = dev[
            (dev.metric == "faulty_pct")
            & (dev.end_round == 800)
            & (dev.start_round >= 600)
        ]

        report.extend([
            "## Fixed-distribution convergence analysis",
            "",
            code_table(late),
            "",
            "![Faulty development success]"
            "(figures/dev_faulty_pct.png)",
            "",
            "![Healthy development success]"
            "(figures/dev_healthy_pct.png)",
            "",
            "Late-training changes describe empirical performance "
            "stability. Nonsignificant changes do not prove convergence.",
            "",
        ])

version_path = ROOT / "version_comparison.csv"

if version_path.exists():
    versions = pd.read_csv(version_path)

    report.extend([
        "## V2 versus V3",
        "",
        code_table(
            versions[versions.metric == "faulty_pct"]
        ),
        "",
        "![Test comparison](figures/version_test.png)",
        "",
        "![Held-out comparison](figures/version_heldout.png)",
        "",
        "V3 changes training duration, curriculum stage length "
        "and computational device. These comparisons do not "
        "isolate the causal effect of training duration.",
        "",
    ])

report.extend([
    "## Fault-specific performance",
    "",
    "![Test fault categories](figures/fault_breakdown_test.png)",
    "",
    "![Held-out fault categories]"
    "(figures/fault_breakdown_heldout.png)",
    "",
    "These breakdowns are descriptive and exploratory.",
    "",
    "## Limitations",
    "",
    "- Seven paired training seeds limit statistical power.",
    "- Prior experiments informed environment and schedule selection.",
    "- Previously evaluated test and held-out missions are reused.",
    "- Inference across seeds does not quantify uncertainty "
    "across all possible missions.",
    "- Confidence intervals are ordinary unadjusted 95% intervals.",
    "- Assigned faults do not necessarily activate.",
    "- Team-size effects do not isolate redundancy from other "
    "team-size-dependent changes.",
    "- Development missions form a small fixed diagnostic panel.",
    "- Training losses are not independent validation losses.",
    "- Empirical performance plateaus do not prove convergence.",
    "",
    "## Conclusion",
    "",
    conclusion,
    "",
    "## Reproducibility",
    "",
    "- [Integrity audit](audit.json)",
    "- [Per-seed metrics](per_seed_metrics.csv)",
    "- [Statistical comparisons](all_statistical_comparisons.csv)",
    "- [Training exposure](training_fault_exposure.csv)",
    "- [Figures](figures/)",
])

(ROOT / "RESULTS.md").write_text(
    "\n".join(report) + "\n"
)

print("FINAL REPORT GENERATED")
print(conclusion)
