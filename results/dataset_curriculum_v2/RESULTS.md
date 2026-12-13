# Dataset Curriculum Learning V2: Final Results

## Executive summary

The proposed optimized forward curriculum did not significantly outperform exposure-matched randomized training. None of the curriculum comparisons survived multiple-comparison correction.

Eight-robot teams exhibited substantially smaller fault-induced success penalties, lower capped delivery times, and higher held-out faulty mission success than four-robot teams.

These exploratory team-size effects remained statistically significant after correction across 215 secondary comparisons.

## Experimental scale

| Component | Total |
| --- | --- |
| Training methods | 5 |
| Robot configurations | 2 |
| Training seeds | 7 |
| Trained policies | 70 |
| Training rounds | 14,000 |
| Training frames | 138,600,000 |
| Intermediate checkpoints | 280 |
| Evaluation jobs | 140 |
| Test evaluation episodes | 103,600 |
| Held-out episodes including controls | 89,600 |
| Total evaluation episodes | 193,200 |
| Approximate runtime | 29h 35m |

## Experimental integrity

All 70 training configurations, 14 paired seed/team-size groups, 140 evaluation jobs and 210 completion markers passed the experimental integrity audit.

All controlled methods used exactly 75 faulty training rounds out of 200, with identical mission occurrences and simulation seeds within each paired group.

Natural training used 91.143% faulty missions on average.

## Overall performance

| Method | Augmented test success | Faulty test success | Healthy test success | Held-out faulty success | Faulty test capped steps |
| --- | --- | --- | --- | --- | --- |
| Natural | 50.69% | 46.82% | 55.49% | 28.93% | 251.91 |
| Matched | 50.00% | 45.98% | 55.01% | 28.56% | 252.78 |
| Forward | 46.99% | 43.28% | 51.59% | 26.97% | 254.42 |
| Reverse | 50.27% | 46.27% | 55.23% | 29.29% | 251.96 |
| Optimized | 48.92% | 44.63% | 54.25% | 27.75% | 253.55 |

Overall test success includes automatically added healthy controls and is not an estimate under the original database mission distribution.

![Test performance](figures/02_test_success.png)

![Held-out performance](figures/03_heldout_success.png)

## Primary hypothesis

Optimized versus matched randomized training on faulty test mission success, equally weighted across team sizes.

| Statistic | Result |
| --- | --- |
| Paired seeds | 7 |
| Mean difference (pp) | -1.3415 |
| 95% CI | [-3.5686, 0.8856] |
| p-value | 0.190955 |
| Cohen's dz | -0.5571 |

The primary hypothesis was not supported. The point estimate favors matched randomized training, but the confidence interval includes zero. This does not establish equivalence.

![Curriculum effects](figures/07_curriculum_effects.png)

## Team-size effects

| Split | Metric | 8 minus 4 robots | 95% CI | Raw p | Holm p | Significant |
| --- | --- | --- | --- | --- | --- | --- |
| test | faulty_pct | +4.864 | [+1.451, +8.278] | 0.0130343 | 1 | No |
| test | faulty_capped_steps | -19.144 | [-22.333, -15.956] | 6.24552e-06 | 0.0013303 | Yes |
| test | fault_cost_pp | -12.429 | [-13.582, -11.276] | 1.95982e-07 | 4.21362e-05 | Yes |
| heldout | faulty_pct | +10.815 | [+8.752, +12.879] | 1.38138e-05 | 0.0029009 | Yes |
| heldout | faulty_capped_steps | -11.848 | [-14.023, -9.674] | 1.10227e-05 | 0.00232578 | Yes |
| heldout | fault_cost_pp | -12.351 | [-14.987, -9.715] | 2.64135e-05 | 0.00546759 | Yes |

Five of six pooled team-size comparisons survived correction. The test faulty-success difference was significant before correction but not afterward.

![Team-size effects](figures/08_team_size_effects.png)

![Fault penalty](figures/04_test_fault_penalty.png)

## Multiple-comparison correction

| Category | Count |
| --- | --- |
| Total comparisons | 216 |
| Primary comparisons | 1 |
| Exploratory comparisons | 215 |
| Unadjusted significant | 37 |
| Holm significant | 15 |
| Bonferroni significant | 15 |

All 15 Holm-significant comparisons concern team size.

## Training dynamics

![Training schedules](figures/01_curriculum_schedules.png)

![Training dynamics](figures/09_training_dynamics.png)

Training curves describe optimization on changing mission distributions. They are not independent validation curves and do not establish underfitting or overfitting.

## Limitations

- The primary curriculum comparison was nonsignificant.
- Seven paired seeds limit sensitivity to small effects.
- Secondary comparisons are exploratory.
- Prior experiments informed environment and schedule selection.
- Team-size effects cannot isolate redundancy from other changes associated with team size.
- Evaluation missions are fixed; inference across training seeds does not quantify uncertainty across all possible missions.
- Confidence intervals are ordinary, unadjusted 95% intervals.
- Assigned faults do not necessarily activate.
- Overall test success includes added healthy controls.

## Conclusion

Under the tested fixed training budget, gradually increasing fault exposure did not reliably improve multi-robot fault tolerance relative to randomized training. Reverse curriculum performed better than forward curriculum numerically, but did not demonstrate corrected statistical superiority.

Larger robot teams showed substantially more consistent robustness benefits. These results support further investigation of team size and redundancy as fault-tolerance mechanisms.

## Reproducibility

- [Experiment README](../../experiments/dataset_curriculum_v2/README.md)
- [Per-seed metrics](per_seed_metrics.csv)
- [Aggregate results](aggregate.csv)
- [Overall results](overall.csv)
- [All statistical comparisons](all_statistical_comparisons.csv)
- [Paired seed differences](paired_seed_differences.csv)
- [Training fault exposure](training_fault_exposure.csv)
- [Figures](figures/)
