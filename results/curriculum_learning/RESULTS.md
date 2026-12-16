# Curriculum Learning for Fault-Tolerant MAPPO

## Research question

Does progressively increasing fault probability improve
cooperative transport compared with constant fault exposure?

## Experimental protocol

Four policies were fine-tuned from the same pretrained baseline
actor using five paired training seeds and 3 million frames
per policy. Critics and optimizers were initialized anew.

| Arm | Episode fault probability |
|---|---|
| Healthy | 0% |
| Matched | 37.5% |
| Standard | 75% |
| Curriculum | 0%, 25%, 50%, 75% |

The curriculum used four equal 750,000-frame stages.
Evaluation used 400 fresh layouts and four fault schedules,
giving 32,000 final evaluation episodes.

## Unseen fault schedules

| Policy | Success@300 | Success@900 | Capped actions | Fault delay |
|---|---:|---:|---:|---:|
| Healthy | 40.45% | 78.55% | 435.19 | 162.89 |
| Matched | 40.67% | 80.23% | 425.36 | 153.68 |
| Standard | 41.13% | 80.20% | 423.81 | 156.09 |
| Curriculum | 40.95% | 79.53% | 431.57 | 156.06 |

## Primary paired comparison

Curriculum saved an average of -6.21 actions relative to matched constant exposure.
The paired 95% confidence interval was [-35.54, 23.12] actions.

Curriculum performed better in 2 of five training seeds.

The experiment did not establish a reliable advantage for
progressive fault exposure over constant matched exposure.
This does not demonstrate equivalence between the methods.

## Development experiments

Short from-scratch training produced weak transport policies.
Increasing training to 6 million frames improved performance.
The pretrained fine-tuning experiment achieved substantially
higher absolute delivery success, motivating the final study.

## Limitations

- All final policies shared one pretrained actor checkpoint.
- Seed 201 informed protocol selection; a sensitivity analysis
  excludes that seed.
- Fault probabilities were matched nominally, not by exact
  realized faulty-agent exposure.
- Evaluation focused on adversarial drive failures.
- Confidence intervals reflect training-seed variation on
  a fixed evaluation layout bank.
- Development comparisons do not match total lifetime
  training budgets.

## Figures

![Success by condition](success_vs_faults.png)

![Fault-induced delay](fault_induced_delay.png)

![Paired effects](paired_seed_effects.png)

![Development experiments](pilot_comparison.png)

![Learning curves](learning_curves.png)

## Supporting data

- `aggregate.csv`: condition-level averages.
- `ood_summary.csv`: unseen-fault performance.
- `paired_effects.csv`: paired 95% confidence intervals.
- `sensitivity.csv`: results excluding seed 201.
- `fault_exposure.csv`: realized faulty-agent exposure.
- `full/`: individual evaluation episodes and summaries.
