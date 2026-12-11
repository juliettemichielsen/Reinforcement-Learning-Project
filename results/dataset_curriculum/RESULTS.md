# Dataset-Based Forward and Reverse Fault Curriculum Learning

## Executive Summary

This study investigates whether the temporal ordering of fault exposure
improves cooperative multi-agent reinforcement learning using the project's
updated mission database.

We compare forward curriculum, reverse curriculum, matched randomized
training, and natural dataset sampling across open and doorway environments
with four and eight robots.

The experiment comprises:

- 48 trained policies
- Three independent training seeds (201, 202, 203)
- 95,040,000 training frames
- 192 saved curriculum checkpoints
- 89,280 final evaluation episodes
- 50,400 intermediate checkpoint evaluation episodes
- 139,680 total formal evaluation episodes

Neither curriculum direction consistently outperforms matched randomized
training. Matched random training achieves the highest aggregate test and
held-out success rates. Natural sampling performs best in open environments,
while matched random training achieves the highest mean success in doorway
environments.

Reverse curriculum exhibits early improvement followed by modest late-stage
performance deterioration, but the results do not establish selective
forgetting of fault-tolerant behavior.

## 1. Experimental Design

### Training Strategies

| Strategy | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Overall faulty missions |
|---|---:|---:|---:|---:|---:|
| Forward curriculum | 0% | 24% | 50% | 76% | 37.5% |
| Reverse curriculum | 76% | 50% | 24% | 0% | 37.5% |
| Matched random | Random | Random | Random | Random | 37.5% |
| Natural sampling | Dataset | Dataset | Dataset | Dataset | Approximately 90% |

The intended curriculum probabilities are 0%, 25%, 50%, and 75%.
Integer rounding over 50 rounds per stage produces the realized
24% and 76% stage probabilities while preserving exactly 37.5%
overall faulty missions.

Forward, reverse, and matched random training use identical sampled
mission multisets for each environment, team size, and training seed.
Their sampled mission composition is identical, but their temporal ordering differs. Simulation seeds are assigned by training round, so individual missions need not have identical initial states across strategies. All 12 matched mission
comparisons were verified.

Natural sampling draws directly from the corresponding training
partition of the mission database.

![Curriculum schedules](figures/07_curriculum_schedules.png)

### Training Configuration

- Algorithm: MAPPO
- Actor initialization: shared pretrained baseline policy
- Training environments: open and doorway
- Team sizes: four and eight robots
- Independent seeds: 201, 202, 203
- Training rounds per policy: 200
- Requested frames per round: 10,000
- Actual frames per round: 9,900
- Total frames per policy: 1,980,000
- PPO epochs: 20
- Learning rate: 0.0001
- GPU: NVIDIA GeForce RTX 5070 Ti
- Checkpoints: every 25% of training

The actor, critic, and optimizer persist across training rounds.
Each round uses a sampled database mission with fresh simulation seeds.

Corner navigation is excluded because of its substantially higher
computational cost.

### Evaluation Protocol

Final policies are evaluated on 48 test missions per configuration,
with 20 episodes per mission. Open evaluation uses the complete test
partition, while doorway evaluation uses a fixed random subset.

Held-out evaluation uses all 48 held-out doorway missions per team size,
with 20 episodes per mission.

Additional healthy twins are evaluated to estimate fault-induced
performance loss. These controls are excluded from primary overall
success calculations unless they belong to the original mission sample.

Intermediate checkpoints are evaluated on a fixed 12-mission
development subset per configuration, with 20 episodes per mission
and additional healthy controls.

Intermediate evaluation includes forward, reverse, and matched random
training. Natural sampling is excluded from checkpoint evaluation
to reduce computational cost.

Failed deliveries receive a capped delivery time of 301 steps.

## 2. Training Fault Exposure

| Configuration | Forward | Reverse | Matched | Natural |
|---|---:|---:|---:|---:|
| Open, 4 robots | 5.537% | 5.494% | 5.504% | 12.910% |
| Open, 8 robots | 2.733% | 2.796% | 2.786% | 6.486% |
| Doorway, 4 robots | 5.502% | 5.507% | 5.492% | 11.910% |
| Doorway, 8 robots | 2.747% | 2.719% | 2.679% | 5.818% |

The three controlled strategies have nearly identical realized
faulty-agent exposure. The largest difference within any configuration
is 0.068 percentage points.

Natural sampling produces approximately 2.1 to 2.4 times as much
faulty-agent exposure.

![Realized training exposure](figures/04_training_exposure.png)

## 3. Final Test Performance

### Delivery Success

| Configuration | Forward | Reverse | Matched | Natural |
|---|---:|---:|---:|---:|
| Open, 4 robots | 58.09% | 57.08% | 57.15% | **58.44%** |
| Open, 8 robots | 81.60% | 82.60% | 82.64% | **83.85%** |
| Doorway, 4 robots | 47.01% | 47.71% | **48.68%** | 42.05% |
| Doorway, 8 robots | 50.31% | 48.85% | **51.28%** | 49.24% |
| Overall | 59.25% | 59.06% | **59.94%** | 58.39% |

![Test performance](figures/01_test_success.png)

### Overall Capped Delivery Time

| Strategy | Mean capped steps |
|---|---:|
| Matched random | **231.14** |
| Forward curriculum | 231.23 |
| Natural sampling | 231.86 |
| Reverse curriculum | 232.67 |

Matched random training achieves the highest aggregate success and
lowest aggregate capped delivery time.

Natural sampling achieves the highest mean success in both open
configurations. Matched random training achieves the highest mean
success in both doorway configurations.

These rankings are descriptive and should not be interpreted as
statistically established superiority.

## 4. Held-Out Generalization

| Configuration | Forward | Reverse | Matched | Natural |
|---|---:|---:|---:|---:|
| Doorway, 4 robots | 22.88% | 22.50% | **23.82%** | 20.17% |
| Doorway, 8 robots | 35.07% | 34.31% | **35.42%** | 34.17% |
| Overall | 28.98% | 28.40% | **29.62%** | 27.17% |

![Held-out performance](figures/02_heldout_success.png)

Matched random training achieves the highest mean held-out success
in both team sizes.

For four-robot doorway navigation, matched random exceeds natural
sampling by 3.65 percentage points on held-out missions and by
6.63 percentage points on test missions.

However, both paired confidence intervals include zero. These
improvements therefore remain exploratory trends.

## 5. Paired Statistical Analysis

Paired differences are computed across the three independent training
seeds. Confidence intervals use Student's t distribution with two
degrees of freedom.

All six forward-versus-reverse success comparisons have confidence
intervals containing zero.

Of 144 exploratory paired comparisons, five unadjusted 95% confidence
intervals exclude zero:

| Configuration | Metric | Favored strategy | Advantage |
|---|---|---|---:|
| Doorway, 4 robots | Success | Matched over forward | 1.667 pp |
| Open, 8 robots | Success | Natural over matched | 1.215 pp |
| Open, 8 robots | Faulty success | Natural over matched | 1.174 pp |
| Open, 8 robots | Capped steps | Forward over natural | 2.512 steps |
| Open, 8 robots | Capped steps | Reverse over natural | 3.988 steps |

For four-robot doorway navigation, matched random exceeds forward
curriculum in all three seeds, with a mean success advantage of
1.667 percentage points and an unadjusted 95% confidence interval
of [1.149, 2.184].

No curriculum strategy demonstrates a reliable overall advantage.

The comparisons are exploratory and are not corrected for multiple
testing. Failure to detect a difference does not establish equivalence.

![Paired effects](figures/08_paired_effects.png)

## 6. Team Size and Fault-Induced Performance Loss

Fault cost is the success rate of the corresponding healthy mission
minus the success rate of the faulty mission.

| Configuration | Forward | Reverse | Matched | Natural |
|---|---:|---:|---:|---:|
| Open, 4 robots | 20.27 | 17.73 | 19.02 | 19.89 |
| Open, 8 robots | 5.08 | 4.43 | 4.85 | 5.34 |
| Doorway, 4 robots | 17.68 | 17.03 | 15.69 | 12.52 |
| Doorway, 8 robots | 2.48 | 2.52 | 3.33 | 2.40 |
| Held-out doorway, 4 robots | 20.97 | 21.98 | 18.89 | 18.06 |
| Held-out doorway, 8 robots | 5.04 | 4.86 | 6.04 | 4.58 |

All values are percentage points.

Eight-robot teams exhibit smaller average fault-induced success
reductions across every strategy and evaluation configuration.
This is consistent with increased team redundancy, although team
size also changes other aspects of the cooperative control problem.

![Fault cost](figures/03_fault_cost.png)

## 7. Learning Dynamics

### Faulty Mission Success

| Strategy | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---:|---:|---:|---:|
| Forward | 63.61% | 64.51% | 64.97% | 65.68% |
| Reverse | 64.50% | 66.19% | 65.93% | 65.25% |
| Matched | 64.20% | 65.93% | 66.67% | 66.59% |

Forward curriculum exhibits gradual average improvement.
Reverse curriculum peaks at stage two before modest deterioration.
Matched random training improves and then approximately plateaus.

![Faulty learning curves](figures/05_faulty_learning_curves.png)

### Healthy Mission Success

| Strategy | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---:|---:|---:|---:|
| Forward | 69.46% | 70.25% | 70.88% | 71.42% |
| Reverse | 69.00% | 71.75% | 71.54% | 70.63% |
| Matched | 70.13% | 72.25% | 72.88% | 72.54% |

![Healthy learning curves](figures/06_healthy_learning_curves.png)

Healthy success in the checkpoint analysis includes the additional
healthy comparison missions. Faulty success uses the original
sampled faulty missions.

### Reverse Curriculum and Forgetting

During the final healthy-only stage of reverse curriculum:

| Configuration | Healthy success change | Faulty success change | Fault cost change |
|---|---:|---:|---:|
| Open, 4 robots | -0.83 pp | -0.76 pp | -0.30 pp |
| Open, 8 robots | -0.83 pp | -0.30 pp | -0.30 pp |
| Doorway, 4 robots | -2.00 pp | -2.64 pp | 0.00 pp |
| Doorway, 8 robots | 0.00 pp | +0.97 pp | -0.56 pp |

Faulty success decreases in three of four configurations, but healthy
success also decreases in three configurations. Mean fault cost
does not increase in any configuration.

All four final-stage faulty-success confidence intervals include zero.

Consequently, the observed late-stage deterioration does not establish
selective forgetting of fault-tolerant behavior. General policy
degradation or training variability remain plausible explanations.

### Early Learning in Four-Robot Doorway Navigation

| Strategy | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---:|---:|---:|---:|
| Forward | 51.11% | 55.00% | 55.69% | 57.36% |
| Reverse | 54.86% | 60.00% | 59.72% | 57.08% |
| Matched | 51.11% | 55.97% | 58.19% | 56.11% |

Reverse curriculum achieves higher early mean faulty success, but
its advantage disappears by the final checkpoint.

This suggests a possible early-learning benefit in this configuration,
rather than an established improvement in learning efficiency or
final performance.

## 8. Limitations

- Three independent training seeds limit statistical power.
- Multiple comparisons are exploratory and unadjusted.
- Doorway test evaluation uses a fixed subset of the full test partition.
- Intermediate checkpoint evaluation uses only 12 primary missions
  per configuration.
- Natural sampling is not included in intermediate checkpoint analysis.
- Corner navigation is excluded due to computational cost.
- Identical sampled training mission multisets do not guarantee
  identical initial states or trajectories across strategies.
- Natural sampling changes both fault frequency and mission composition.
  Its comparison cannot isolate the causal effect of fault frequency.
- Fault activation can depend on policy behavior and mission progress.
- The experiment uses pretrained actor initialization; conclusions
  may not generalize to training entirely from scratch.
- The absence of statistically detectable differences does not establish
  equivalence or the absence of smaller curriculum effects.

Bar-chart error bars and learning-curve shading represent standard
deviations across training seeds. Paired-effect plots show unadjusted
95% confidence intervals.

## 9. Conclusion

Under matched mission composition and nearly identical realized fault
exposure, neither increasing nor decreasing fault curricula consistently
outperform randomized training.

Matched randomized training achieves the highest aggregate final
performance, while the relative effectiveness of natural fault-heavy
sampling appears to depend on the environment.

Reverse curriculum shows a possible early-learning advantage in
four-robot doorway navigation, but no reliable final advantage and
no convincing evidence of selective catastrophic forgetting.

Larger teams consistently exhibit smaller average fault-induced
performance reductions.

These results extend the earlier curriculum study to more diverse
fault types, event-triggered failures, observation and action noise,
multiple team sizes, and constrained navigation environments.

## 10. Data and Reproducibility

- final_metrics.csv: per-policy final evaluation metrics
- aggregate.csv: configuration-level final results
- overall.csv: aggregate strategy comparisons
- paired_effects.csv: paired effects and confidence intervals
- fault_exposure.csv: scheduled and realized training exposure
- stage_metrics.csv: per-checkpoint evaluation metrics
- stage_aggregate.csv: configuration-level checkpoint results
- stage_overall.csv: aggregate learning dynamics
- stage_changes.csv: paired checkpoint changes
- test/: raw test evaluation results
- heldout/: raw held-out evaluation results
- stages/: raw checkpoint evaluation results
- figures/: eight figures in PNG and vector PDF formats

Reproduction instructions are provided in
experiments/dataset_curriculum/README.md.
