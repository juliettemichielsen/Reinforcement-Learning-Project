# Dataset Curriculum Learning V3

## Executive summary

The primary comparison did not establish a statistically reliable difference between optimized curriculum and exposure-matched randomized training. This does not establish equivalence.

## Experimental design

- Five training methods: natural, matched, forward, reverse and optimized.
- Doorway environments with four and eight robots.
- Seven paired training seeds (201–207).
- 800 training rounds per policy.
- 7.92 million training frames per policy.
- 20 PPO epochs per training round.
- Learning rate: 0.0001.
- Entropy coefficient: 0.003.
- Controlled methods share mission occurrences and simulation seeds.
- Controlled methods use exactly 37.5% faulty missions.
- CPU training and evaluation throughout.

## Experimental integrity and scale

```json
{
  "training_models": 70,
  "training_rounds": 56000,
  "training_frames": 554400000,
  "round_checkpoints": 1190,
  "paired_groups": 14,
  "final_evaluation_jobs": 140,
  "final_evaluation_episodes": 193200,
  "development_episodes": 285600,
  "total_evaluation_episodes": 478800,
  "complete_checkpoint_rounds": [
    0,
    50,
    100,
    150,
    200,
    250,
    300,
    350,
    400,
    450,
    500,
    550,
    600,
    650,
    700,
    750,
    800
  ],
  "complete_checkpoint_cohorts": 17,
  "natural_faulty_exposure_pct": 91.53571428571429
}
```

## Overall performance

```
  split       arm  success_pct  faulty_pct  healthy_pct  capped_steps  faulty_capped_steps  fault_cost_pp  activated_fault_cost_pp
heldout   forward      24.9330     24.9330          NaN      272.1924             272.1924         8.1027                  11.6161
heldout   matched      25.6548     25.6548          NaN      272.2640             272.2640         7.7827                  11.3964
heldout   natural      26.9792     26.9792          NaN      270.7406             270.7406         8.3110                  13.5083
heldout optimized      24.1518     24.1518          NaN      274.5580             274.5580         7.4777                  13.1524
heldout   reverse      25.5878     25.5878          NaN      272.8153             272.8153         6.9345                  11.6866
   test   forward      41.2355     37.6394      45.7035      251.2187             255.4043         7.6394                   8.9988
   test   matched      42.1766     38.5540      46.6775      252.2450             256.4609         7.9268                   9.5458
   test   natural      44.9952     41.3415      49.5346      248.2358             252.8321         7.7526                   9.4564
   test optimized      39.1651     35.9059      43.2143      256.3880             260.4993         6.8815                   8.3341
   test   reverse      40.8012     37.3171      45.1299      253.8375             258.4204         6.6115                   8.0645
```

Overall test success includes added healthy controls.

![Test performance](figures/02_test_success.png)

![Held-out performance](figures/03_heldout_success.png)

## Primary hypothesis

Optimized minus matched faulty test success, equally weighted across robot counts within each training seed.

- Mean difference: -2.6481 pp
- 95% CI: [-8.2436, +2.9474]
- Two-sided p-value: 0.290870
- Cohen's dz: -0.4377

The primary comparison did not establish a statistically reliable difference between optimized curriculum and exposure-matched randomized training. This does not establish equivalence.

![Curriculum effects](figures/07_curriculum_effects.png)

## Multiple comparisons

- Total comparisons: 216
- Primary comparisons: 1
- Exploratory comparisons: 215
- Holm-significant comparisons: 25
- Significant curriculum comparisons including primary: 0

## Team-size effects

```
  split              metric  mean_difference   ci_low  ci_high  p_value  p_holm
   test          faulty_pct          30.9512  24.3226  37.5799   0.0000  0.0055
   test faulty_capped_steps         -51.2455 -59.6000 -42.8909   0.0000  0.0011
   test       fault_cost_pp          -5.5401  -6.9429  -4.1373   0.0001  0.0139
heldout          faulty_pct          30.4762  25.6677  35.2847   0.0000  0.0010
heldout faulty_capped_steps         -39.7600 -45.6730 -33.8470   0.0000  0.0007
heldout       fault_cost_pp          -7.4137  -9.5367  -5.2907   0.0001  0.0276
```

![Team-size effects](figures/08_team_size_effects.png)

## Training dynamics

![Training schedules](figures/01_curriculum_schedules.png)

![Training dynamics](figures/09_training_dynamics.png)

## Fixed-distribution convergence analysis

```
      arm     metric  start_round  end_round  n_seeds  mean_change  ci_low  ci_high  p_value  cohens_dz  p_holm
  natural faulty_pct          600        800        7      -2.7232 -4.7512  -0.6952   0.0167    -1.2419     1.0
  natural faulty_pct          700        800        7      -0.9375 -1.9525   0.0775   0.0645    -0.8542     1.0
  natural faulty_pct          750        800        7       0.8482 -1.9174   3.6139   0.4814     0.2836     1.0
  matched faulty_pct          600        800        7       0.4018 -2.0490   2.8525   0.7022     0.1516     1.0
  matched faulty_pct          700        800        7       1.0714 -4.3685   6.5114   0.6469     0.1822     1.0
  matched faulty_pct          750        800        7      -1.0268 -3.8522   1.7986   0.4081    -0.3361     1.0
  forward faulty_pct          600        800        7      -2.1875 -8.5283   4.1533   0.4309    -0.3191     1.0
  forward faulty_pct          700        800        7      -2.0982 -5.0442   0.8478   0.1320    -0.6587     1.0
  forward faulty_pct          750        800        7      -1.1161 -3.2192   0.9870   0.2418    -0.4908     1.0
  reverse faulty_pct          600        800        7      -1.6518 -7.7752   4.4717   0.5337    -0.2495     1.0
  reverse faulty_pct          700        800        7      -2.1875 -6.6556   2.2806   0.2761    -0.4528     1.0
  reverse faulty_pct          750        800        7      -2.0089 -4.5770   0.5591   0.1041    -0.7235     1.0
optimized faulty_pct          600        800        7       0.8929 -3.3430   5.1288   0.6245     0.1949     1.0
optimized faulty_pct          700        800        7       1.0714 -2.2569   4.3997   0.4608     0.2977     1.0
optimized faulty_pct          750        800        7       0.0893 -4.0847   4.2632   0.9600     0.0198     1.0
```

![Faulty development success](figures/dev_faulty_pct.png)

![Healthy development success](figures/dev_healthy_pct.png)

Late-training changes describe empirical performance stability. Nonsignificant changes do not prove convergence.

## V2 versus V3

```
  split       arm     metric  n_seeds  v2_mean  v3_mean  mean_change   ci_low  ci_high  p_value  p_holm
heldout   forward faulty_pct        7  26.9717  24.9330      -2.0387  -5.7630   1.6857   0.2289  1.0000
heldout   matched faulty_pct        7  28.5565  25.6548      -2.9018  -5.1112  -0.6924   0.0183  0.4910
heldout   natural faulty_pct        7  28.9286  26.9792      -1.9494  -6.6269   2.7281   0.3472  1.0000
heldout optimized faulty_pct        7  27.7530  24.1518      -3.6012  -7.8545   0.6521   0.0837  1.0000
heldout   reverse faulty_pct        7  29.2932  25.5878      -3.7054  -6.5887  -0.8220   0.0200  0.4989
   test   forward faulty_pct        7  43.2840  37.6394      -5.6446 -10.9587  -0.3305   0.0407  0.7999
   test   matched faulty_pct        7  45.9756  38.5540      -7.4216 -11.2076  -3.6356   0.0030  0.0873
   test   natural faulty_pct        7  46.8206  41.3415      -5.4791  -8.1843  -2.7739   0.0026  0.0769
   test optimized faulty_pct        7  44.6341  35.9059      -8.7282 -15.3653  -2.0911   0.0182  0.4910
   test   reverse faulty_pct        7  46.2718  37.3171      -8.9547 -13.5798  -4.3296   0.0032  0.0896
```

![Test comparison](figures/version_test.png)

![Held-out comparison](figures/version_heldout.png)

V3 changes training duration, curriculum stage length and computational device. These comparisons do not isolate the causal effect of training duration.

## Fault-specific performance

![Test fault categories](figures/fault_breakdown_test.png)

![Held-out fault categories](figures/fault_breakdown_heldout.png)

These breakdowns are descriptive and exploratory.

## Limitations

- Seven paired training seeds limit statistical power.
- Prior experiments informed environment and schedule selection.
- Previously evaluated test and held-out missions are reused.
- Inference across seeds does not quantify uncertainty across all possible missions.
- Confidence intervals are ordinary unadjusted 95% intervals.
- Assigned faults do not necessarily activate.
- Team-size effects do not isolate redundancy from other team-size-dependent changes.
- Development missions form a small fixed diagnostic panel.
- Training losses are not independent validation losses.
- Empirical performance plateaus do not prove convergence.

## Conclusion

The primary comparison did not establish a statistically reliable difference between optimized curriculum and exposure-matched randomized training. This does not establish equivalence.

## Reproducibility

- [Integrity audit](audit.json)
- [Per-seed metrics](per_seed_metrics.csv)
- [Statistical comparisons](all_statistical_comparisons.csv)
- [Training exposure](training_fault_exposure.csv)
- [Figures](figures/)

## Exploratory Development-Based Checkpoint Selection

### Method

Each of the 70 trained policies was evaluated on a fixed development
panel at 17 checkpoints, from round 0 to round 800 in increments of 50.
The best checkpoint for each policy was selected by maximizing faulty
development mission success, breaking ties using lower capped delivery
time and then the earlier checkpoint.

Test and held-out outcomes were not used for checkpoint selection.
The original round-800 results remain the primary fixed-budget
experimental results.

All 70 selected checkpoints were evaluated on the same test and held-out
mission sets as their corresponding final checkpoints, producing
193,200 additional evaluation episodes, including healthy controls.

### Selected versus Final Checkpoint Performance

| Method | Final test | Selected test | Change (pp) | Final held-out | Selected held-out | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Natural | 41.34% | 42.91% | +1.57 | 26.98% | 27.96% | +0.98 |
| Matched | 38.55% | 41.88% | +3.33 | 25.65% | 27.61% | +1.96 |
| Forward | 37.64% | 41.38% | +3.74 | 24.93% | 27.63% | +2.69 |
| Reverse | 37.32% | 42.73% | +5.41 | 25.59% | 28.46% | +2.87 |
| Optimized | 35.91% | 42.72% | +6.81 | 24.15% | 27.98% | +3.82 |
| All methods | 38.15% | 42.32% | +4.17 | 25.46% | 27.93% | +2.47 |

All five methods improved in mean faulty mission success on both
evaluation splits after development-based checkpoint selection.

### Statistical Analysis

Paired comparisons used seven training seeds as statistical units.
Holm correction was applied across 90 exploratory comparisons.

Of these comparisons, 48 were nominally significant and two remained
significant after Holm correction:

- Pooled faulty test capped delivery time decreased by 8.39 steps
  (95% unadjusted CI [-11.02, -5.75], Holm p = 0.02134).
- Four-robot faulty test success increased by 5.12 percentage points
  (95% unadjusted CI [3.28, 6.96], Holm p = 0.04410).

Pooled faulty test success increased by 4.17 percentage points
(raw p = 0.00101, Holm p = 0.08711), while held-out success increased
by 2.47 percentage points (raw p = 0.00675, Holm p = 0.52021).
Neither pooled success improvement survived multiple-comparison
correction.

### Interpretation and Limitations

None of the 70 policies selected its round-800 checkpoint.
The mean selected checkpoint occurred at approximately round 307.

These findings indicate that extended MAPPO training does not
necessarily improve generalization and that development-based
checkpoint selection can improve certain performance metrics.

The checkpoint-selection analysis is exploratory. Development gains
are optimistic by construction, evaluation splits were reused across
experiment versions, and checkpoint hashes were not recorded during
evaluation. Mathematical convergence, overfitting as a causal
mechanism, and curriculum superiority have not been established.

### Additional Figures

- [Selected test success](figures/selected_test_success.png)
- [Selected held-out success](figures/selected_heldout_success.png)
- [Selected checkpoint distribution](figures/selected_checkpoint_distribution.png)
- [Paired checkpoint effects](figures/selected_paired_effects.png)

### Final V3 Computational Totals

| Metric | Total |
|---|---:|
| Trained policies | 70 |
| Training rounds | 56,000 |
| Training frames | 554,400,000 |
| Round checkpoints | 1,190 |
| Final checkpoint evaluation episodes | 193,200 |
| Development evaluation episodes | 285,600 |
| Selected checkpoint evaluation episodes | 193,200 |
| Total evaluation episodes | 672,000 |
| Total evaluation jobs | 1,470 |
| Research figures | 22 |
| Passing unit tests | 51 |
