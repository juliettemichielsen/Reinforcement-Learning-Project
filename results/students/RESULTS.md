# Can a robot learn recovery using its own observations?

Five pairs of local policies started from the same nominal checkpoint. Each trained for 600,000 new simulator transitions. For the student, the paired frozen teacher labeled states that the student visited. The student chose every executed action. Both local actors used the same 11 current observation values. Teacher labels and simulator fault flags were unavailable to both deployed local actors.

| Fault and onset | Direct MAPPO | Student | Privileged teacher | Student minus direct, pp (95% CI) | Student minus teacher, pp (95% CI) |
|---|---:|---:|---:|---:|---:|
| Opposing push, action 0 | 56.05% | 67.40% | 66.50% | +11.35 (+7.71 to +14.99) | +0.90 (-0.81 to +2.61) |
| Healthy | 66.65% | 80.55% | 80.30% | +13.90 (+10.04 to +17.76) | +0.25 (-2.41 to +2.91) |
| Frozen, action 0 | 62.75% | 76.60% | 76.45% | +13.85 (+10.07 to +17.63) | +0.15 (-2.35 to +2.65) |
| Frozen, action 75 | 62.45% | 76.70% | 76.85% | +14.25 (+10.42 to +18.08) | -0.15 (-2.59 to +2.29) |
| Random force, action 0 | 63.15% | 76.65% | 76.90% | +13.50 (+9.56 to +17.44) | -0.25 (-2.78 to +2.28) |
| Random force, action 75 | 64.75% | 77.10% | 76.75% | +12.35 (+8.91 to +15.79) | +0.35 (-1.57 to +2.27) |
| Opposing push, action 75 | 66.25% | 79.95% | 80.05% | +13.70 (+9.64 to +17.76) | -0.10 (-2.23 to +2.03) |

## Recovery behavior

On the same 281,592 healthy-robot decisions during first contact and the remainder of the active fault, the mean squared difference from the teacher’s push was 0.0409 for direct MAPPO and 0.0084 for the student (79.4% less error). The paired error difference was 0.0325 (95% interval 0.0236 to 0.0414). Each training seed has equal weight. The teacher generated these recovery trajectories. Delivery is measured on separate rollouts in which each policy controls its own team.

## Fixed decisions

- Closer imitation of teacher recovery actions passed. Require the lower bound on direct minus student error to exceed zero.
- Meaningful delivery gain passed. Require at least five points over direct MAPPO in early opposing faults, with a lower bound above zero.
- Healthy performance passed. Require the lower bound on student minus direct to exceed −2 points.
- Within five delivery points of the privileged teacher passed. Require the lower bound on student minus teacher to exceed −5 points in the primary condition.

Intervals describe training-seed variation on the same 400 fresh layouts. The teacher had privileged observations and 3.6M prior fault-aware training transitions. Its training and inference for labeling carry extra cost beyond the student’s 600,000 transitions. These results apply to a memoryless local policy and the tested simulator conditions.

[Per-seed delivery counts](paired_deliveries.csv) · [Per-seed action errors](action_fidelity.csv) · [Delivery rates and intervals](delivery.csv)

![Paired results across the five seeds](student_results.png)

Gray lines show training pairs. The dark line shows their mean.
