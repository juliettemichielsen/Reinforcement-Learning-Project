# What helped the robots deliver?

[Reproduction guide](../experiments/extension/README.md) · [Benchmark definitions](benchmark.md) · [Transfer and stability protocol](../experiments/extension/PROTOCOL.md)

## Doorway delivery improved most when robots changed how they approached the crate

The contact controller steers a robot into position, then uses the frozen open-floor pushing policy near the crate. Once the crate approaches the doorway, the robot switches to the final goal. [Contact residual PPO](../experiments/matched/train.py) learns a correction of at most 0.5 per coordinate. The final command stays within the simulator's actuator limits.

The four methods used five training seeds, the same mission stream and three candidate learning rates per method. Two additional seeds selected each rate on development data. Each fit received 23,997,600 scheduled simulator steps, rounded to 24M. Pretraining, planning and expert computation have separate costs. MAPush and residual PPO are [adaptations to VMAS](../experiments/matched/README.md#which-methods-are-comparable).

| Doorway, 8 robots | All test | Healthy | Assigned a fault | Opposing from step 0 | Held-out |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain MAPPO | 60.09% | 60.76% | 60.02% | 52.93% | 44.24% |
| MAPush adaptation | 64.28% | 69.19% | 63.79% | 43.99% | 51.09% |
| Routed residual PPO | 67.43% | 74.28% | 66.75% | 48.32% | 53.94% |
| Contact residual PPO | **92.78%** | **96.71%** | **92.39%** | **77.08%** | **88.53%** |

Each fit faced 528 test missions and 48 held-out missions, with 100 starts per mission. Each mission has equal weight. The test set contains 48 healthy and 480 fault-assigned missions. A team can finish before an event triggers. Use the immediate-opposition column for a fault that every start experienced. We had inspected the held-out schedules before this study.

The contact residual advantage over plain MAPPO ranged from 30.03 to 34.25 percentage points across paired fits. The crate crossed the doorway center line on 98.98% of attempts with contact residual and 62.02% with plain MAPPO. That difference points to approach and entry as a major source of the gain. The [16M ablation](matched-results.md) also shows that the fixed contact controller alone reached 91.48%. The learned correction explains only part of the gain.

[Endpoint table](../results/extension/tables/endpoints.csv) · [Per-seed scores](../results/extension/tables/extended_seeds.csv) · [Work and optimizer updates](../results/extension/tables/work.csv) · [Rate search](../results/matched/tables/search.csv)

## How far did training progress?

| Doorway method | 16M | 20M | 24M | Last scored checkpoint | Two-panel stopping rule |
| --- | ---: | ---: | ---: | ---: | --- |
| Plain MAPPO | 56.52% | 58.29% | 60.09% | 63.62% at 36M | Inconclusive |
| MAPush adaptation | 60.24% | 62.46% | 64.28% | 66.60% at 36M | Passed |
| Routed residual PPO | 63.86% | 65.68% | 67.43% | 67.47% at 32M | Passed |
| Contact residual PPO | 92.51% | 92.68% | 92.78% | 92.78% at 24M | Not assessed |

Contact residual passed the [original stability check](../results/extension/tables/drift.csv) on eight development missions at 20M and 24M. Test delivery rose 0.10 percentage points between these checkpoints (paired 95% interval −0.15 to +0.35). The follow-up covered the three baselines only.

The [follow-up rule](../experiments/extension/PROTOCOL.md) required agreement across two development panels. Every 4M steps, we compared the latest four snapshots against the previous four on eight missions and successive checkpoints on 232 other missions. Both paired 95% intervals had to lie within ±2 percentage points at two consecutive checks. Test scores served as a cross-check.

Plain MAPPO still failed this rule at 36M. A later 40M run trained all five seeds but has incomplete scoring, so the table stops at the last fully evaluated checkpoint. The results establish a lead at matched budgets. Superiority at convergence remains open.

[Stopping decisions](../results/extension/tables/convergence.csv) · [Seed changes](../results/extension/tables/convergence_seeds.csv) · [Development curves](../results/extension/tables/curves.csv)

## Doorway results depend on the pretrained pusher

At 16M scheduled steps, contact residual PPO delivered 92.51% with the original pusher and plain MAPPO delivered 56.52%. That comparison varied the downstream training seed. We then held the downstream seed at 0 and retrained each method separately with five new open-floor pushers. Each pusher had trained for 20M steps. Both fixed controllers used the same pushers and mission starts.

| Eight robots, mean delivery | Test | Healthy | Assigned a fault | Opposing from step 0 | Held-out |
| --- | ---: | ---: | ---: | ---: | ---: |
| Contact residual PPO | 60.48% | 67.10% | 59.82% | 49.83% | 52.25% |
| Fixed contact | 59.74% | 65.87% | 59.12% | 49.75% | 51.77% |
| Fixed rear | 58.46% | 64.15% | 57.90% | 49.24% | 50.47% |
| Plain MAPPO | 59.29% | 60.90% | 59.13% | 51.15% | 45.43% |

Contact residual beat plain MAPPO on three of five pushers. The mean test difference was +1.19 percentage points, with a paired 95% Student interval of [−7.54, +9.92]. On the previously examined held-out schedules the difference was +6.82 points [−3.15, +16.78]. Neither comparison establishes a consistent advantage across pushers.

The drop from healthy delivery to immediate opposition was larger for contact residual on all five pushers. The average drop was 17.27 points versus 9.75 for plain MAPPO. These runs give no evidence that the residual specifically improves recovery from opposition. Each fit used one downstream seed, so the intervals describe variation across these pushers only.

[Delivery counts by pusher](../results/extension/tables/contact_pusher_counts.csv) · [Paired differences](../results/extension/tables/contact_pusher_paired.csv) · [Rerun the comparison](../experiments/extension/README.md#retrain-doorway-controllers-on-five-pushers)

## Learned effort control helped all five independent pushers

In a separate experiment, we fitted a local effort controller to each of the same five pushers. We rescored fixed rear alongside each experiment on its own machine. Small numerical differences between machines can change trajectories, so compare each controller with its own fixed rear row.

The controller reads recent observations and its own commands. Every 30 steps, starting at step 50, it can keep the rear boost, reduce effort, increase effort or reposition. During training, paired simulations estimate which actions restore a delivery and which lose one. At deployment the learned controller receives no fault flag. The oracle control receives the actual onset.

| Controller | Test | Healthy | Assigned a fault | Held-out | Wall steps per test attempt |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed rear boost | 58.50% | 64.41% | 57.91% | 50.48% | 38.43 |
| Learned, requires alarm | 58.53% | 64.41% | 57.94% | 50.51% | 38.43 |
| Learned, no alarm required | **74.44%** | **81.86%** | **73.70%** | **65.53%** | **30.70** |

The learned controller without the alarm gained 11.98 to 23.65 points on test across pushers. All five also improved on the held-out schedules. Average squared drive fell from 1,015.91 to 837.14 per test attempt. Successful attempts took 204.79 steps on average versus 195.59 with fixed rear effort. The sets of successful starts differ.

The healthy gain exceeded the fault-assigned gain. Requiring a learned alarm nearly eliminated the benefit. These results support continuous coordination. They leave reliable fault recognition and a benefit specific to failures unresolved. The no-alarm result comes from an ablation. The separate confirmation panel remains unused.

[Eight controllers](../results/recovery/benchmark.csv) · [Each pusher](../results/recovery/by_pusher.csv) · [Pilot contrasts](../results/recovery/pilot_contrasts.csv) · [Decision rule](../experiments/extension/recognition.py)

## What changed after a robot began pushing the wrong way?

In a separate [paired experiment](../experiments/after_fault/PROTOCOL.md), the original pusher experienced opposition at step 55 or 85. Every controller followed the same trajectory within a condition through step 109. The interventions began at step 110.

Among 2,390 attempts where the fault started, 457 succeeded in the healthy twin and failed under unboosted opposition. A rear boost restored **152 of 457** and introduced 20 new losses. Boosting all nearby robots restored **124 of 457** and introduced 44 losses. The learned one-time selector restored 153 and introduced 19 losses, a small difference from the fixed rule.

A different comparison used five independent pushers and rotated the same number of boosts among nearby robots. Rear and rotated allocation each delivered **14,792 of 29,857** triggered opposition attempts. The results do not establish a general advantage for rear placement.

[Recovery counts](../results/after_fault/transitions.csv) · [Paired effects](../results/after_fault/differences.csv) · [Spatial replication](../results/recovery/spatial.csv)

## Wall contact and throughput

The [passage panel](../results/deadline/passage.csv) used 20 reset groups, four conditions and 80 starts per condition. Half the groups shifted the doorway geometry. This exploratory panel uses the original pusher and separate missions from the official benchmark.

| Metric over 6,400 starts per controller | Plain MAPPO, 16M | Fixed rear boost |
| --- | ---: | ---: |
| Delivery by 300 steps | 65.41% | 93.08% |
| Mean crate-wall contact steps | 106.47 | 19.11 |
| Continuous contact for at least 100 steps | 39.80% | 0.98% |
| Delivery without wall contact | 16.94% | 42.25% |
| Deliveries per 1,000 simulated team steps | 3.12 | 5.02 |

A contact step means that the crate overlaps any wall post under the VMAS tolerance. Count the step once even if several posts overlap. Throughput includes every timeout at 300 steps. Squared actuator commands measure simulated effort. Physical damage and energy consumption were outside this experiment.

[Passage figure](../results/deadline/passage.png) · [Same-start successes](../results/deadline/paired_deliveries.csv) · [All-start contrasts](../results/deadline/passage_contrasts.csv)

## Corner transfer and supervision

### Learned handoff and routed residual PPO with eight robots

We took policies trained with four robots for 16M steps and ran them with eight robots without retraining. Both methods faced the same 100 starts per mission. The handoff delivered more often in all five training seeds. Of 352,000 paired test attempts, only the handoff succeeded on 6,058 and only routed residual PPO succeeded on 1,763.

| Condition | Missions | Routed residual PPO | Handoff | Handoff gain in points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| All test | 704 | 96.79% | 98.01% | +1.22 [+0.36, +2.08] |
| Healthy | 64 | 97.69% | 98.82% | +1.13 [+0.43, +1.84] |
| Opposing from step 0 | 64 | 88.87% | 91.11% | +2.24 [−0.45, +4.94] |
| Held-out | 64 | 97.65% | 98.81% | +1.15 [+0.43, +1.88] |

The table gives mean delivery and pointwise 95% Student intervals for the difference across five paired training seeds with one shared pusher. The handoff reduced the drop from healthy to opposed delivery by an estimated 1.11 points [−1.23, +3.45]. The overall advantage is clear on these missions. The interval for the reduction in the opposition penalty includes zero, so we cannot attribute the gain specifically to fault recovery.

[All conditions and seed spread](../results/extension/tables/corner8_paired.csv) · [Paired counts by seed](../results/extension/tables/corner8_paired_seeds.csv) · [Reproduce the comparison](../experiments/extension/README.md#compare-eight-robot-corner-policies)

### Transfer and imitation learning

We froze the four-robot policies at 16M and ran them with eight robots. On fault-assigned test missions the learned handoff reached **97.92%**, DAgger 98.23%, cloning 98.18% and plain MAPPO 85.55%. The handoff minus DAgger gap was −0.31 points, with a paired 95% interval of −0.98 to +0.36. The change in that gap between team sizes was +0.45 points, with an interval of −0.34 to +1.25. Both intervals include zero.

The [45-fit supervision study](../results/supervision/efficiency.csv) separately compared three methods, three retained-label caps and five seeds on the four-robot corner. At 32,000 retained examples, handoff reached 96.69%, DAgger 96.90% and cloning 96.33%. Handoff received extra switch labels and made 32.4M teacher queries. DAgger and cloning made 64M each. Retention caps align stored examples only. Avoid claims about equal supervision cost or wall-clock speed.

[Transfer table](../results/extension/tables/transfer.csv) · [Paired intervals](../results/extension/tables/contrasts.csv) · [Transfer by seed](../results/extension/tables/transfer_seeds.csv)
