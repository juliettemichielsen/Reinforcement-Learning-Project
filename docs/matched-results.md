# What improves crate delivery at 16 million steps?

[Later results and independent replication](results.md)

Juliette’s transport benchmark · 8 robots at the doorway · 4 at the corner · five training seeds

**The strongest evidence is for the contact controller.** Giving that controller to residual PPO raised doorway delivery from 63.86% to **92.51%**. With the same starting controller, our GRU reached 91.49% and the fixed controller alone reached 91.48%. On the corner, DAgger and teacher-only cloning both delivered about 97%.

The comparison supports a claim about performance at a matched training budget. On the doorway every seed of plain MAPPO, the MAPush transfer and the original residual PPO still improved from 12M to 16M. We cannot claim that all competitors have converged or that the GRU is superior.

[Protocol](../experiments/matched/PROTOCOL.md) · [Implementation and reproduction](../experiments/matched/README.md) · [Training curves](../results/matched/tables/curves.csv) · [All seed scores](../results/matched/tables/seeds.csv)

## 12M and 16M results

Delivery is the percentage of episodes completed by the deadline, averaged equally over missions and then over training seeds. The change column gives 16M minus 12M in percentage points with a paired 95% interval. The final column reports a separate set of fault schedules examined in earlier work. None of those scores were used to choose a trial.

| Doorway | Test 12M | Test 16M | Change [95% interval] | Sustained plateau | Held-out 16M |
| --- | ---: | ---: | ---: | :---: | ---: |
| Plain MAPPO | 55.37 | 56.52 | +1.15 [0.22, 2.08] | No | 41.17 |
| MAPush transfer | 57.78 | 60.24 | +2.46 [1.53, 3.40] | No | 46.90 |
| Residual PPO, routed pusher | 61.18 | 63.86 | +2.67 [1.03, 4.32] | No | 50.41 |
| Our GRU, contact controller | 91.48 | 91.49 | +0.01 [−0.01, 0.03] | Yes | 87.84 |
| DAgger, original teacher | 69.14 | 69.64 | +0.50 [−4.51, 5.50] | No | 50.09 |
| Residual PPO, contact controller | **92.08** | **92.51** | +0.42 [0.01, 0.83] | Yes | **88.70** |
| DAgger, contact teacher | 91.22 | 91.12 | −0.10 [−0.85, 0.65] | Yes | 87.94 |

| Corner | Test 12M | Test 16M | Change [95% interval] | Sustained plateau | Held-out 16M |
| --- | ---: | ---: | ---: | :---: | ---: |
| Plain MAPPO | 79.15 | 76.37 | −2.78 [−6.56, 1.01] | No | 77.69 |
| MAPush transfer | 91.95 | 92.15 | +0.20 [−0.13, 0.54] | Yes | 94.66 |
| Residual PPO | 95.67 | 95.81 | +0.14 [−0.15, 0.43] | Yes | 97.78 |
| Our learned handoff | 96.42 | 96.16 | −0.26 [−1.12, 0.59] | No | 98.65 |
| DAgger | **96.97** | **96.89** | −0.08 [−0.49, 0.32] | Yes | **99.11** |

The scripted pusher scored 57.05% at the doorway and 79.72% at the corner. The fixed corner redirect reached 96.50%. Our handoff beat plain MAPPO by 19.78 points [13.53, 26.04], but DAgger beat the handoff by 0.73 [0.17, 1.30]. On doorway the contact residual beat the GRU by 1.01 [0.57, 1.46] on test and 0.86 [0.05, 1.67] on the held-out schedules. Its 1.38-point test lead over contact DAgger was uncertain [−0.11, 2.88]. These comparisons describe the implemented systems on this benchmark.

![Individual training seeds, mean development delivery, and full test change with paired intervals](../results/matched/tables/comparison.png)

### What counts as stable

We saved 64 snapshots for every main fit. At 12M and again at 16M, we calculated the difference between the last four and preceding four development scores within each seed. A sustained plateau requires all three 95% intervals to lie inside ±2 points, covering both local windows and the full 12M to 16M test change. A narrow interval around a small positive change can qualify. A wide interval containing zero cannot. [Window checks](../results/matched/tables/stability.csv) · [Endpoint checks](../results/matched/tables/change.csv)

The distinction matters for doorway residual PPO. Its local windows both looked stable, yet it gained 2.67 points over the longer test interval. Our corner handoff shows the opposite pattern. Its full test change was small, but its final development interval was [−1.10, 4.11]. The original doorway DAgger changed by −4.75 to +4.38 points across seeds. Its small mean change hides that variability. A plateau here describes the observed budget, with no guarantee about longer training.

## Why performance differs

### MAPush often loses the crate before it clears the doorway

The [MAPush paper](https://arxiv.org/pdf/2411.07104) and [released controller](https://github.com/collaborative-mapush/MAPush/blob/main/mqe/envs/wrappers/go1_push_upper_wrapper.py) plan a crate path and learn one shared subgoal. Their high-level and mid-level policies act at the same frequency. We verified the same timing, centralized state, subgoal sign, shared goal, nonzero PPO updates and frozen low-level weights. Our original transfer omitted the reference and obstacle reward terms. The new run includes goal distance, reference tracking and obstacle proximity, scaled for this simulator. Our transfer uses a bounded offset from the reference, a common pretrained VMAS pusher and a planar crate. The published system has a larger goal range and task-specific quadruped controllers.

We found and fixed a real planner error. Sampled collision checks allowed at least one reference point to penetrate a post on 29 of 2,400 doorway and 13 of 3,200 corner geometry and start combinations. The new swept check reduced both counts to zero. All 12 affected search trials were discarded and repeated. A clear reference still leaves the team with the problem of getting robots behind the crate. [Geometry audit](../results/matched/tables/paths.csv) · [Planner strata](../results/matched/tables/planner.csv)

| Doorway, 16M | Failed before entry | Failed after entry | Delivered |
| --- | ---: | ---: | ---: |
| Plain MAPPO | 42.18 | 1.30 | 56.52 |
| MAPush transfer | 25.18 | 14.58 | 60.24 |
| Residual PPO, routed | 18.35 | 17.79 | 63.86 |
| Residual PPO, contact | 0.93 | 6.56 | 92.51 |
| Our GRU | 0.83 | 7.68 | 91.49 |
| DAgger, original | 16.01 | 14.35 | 69.64 |
| DAgger, contact | 0.87 | 8.01 | 91.12 |

All columns use all test episodes as their denominator. Minor discrepancies reflect rounding. Entry means the center of the crate first crossed the wall line. MAPush achieved 95.89% where a direct path existed, 55.78% on starts requiring RRT and 47.63% on fallback starts. The contact residual scored 99.49%, 91.78% and 88.33% on those same subsets. This is consistent with a positioning problem on difficult approaches. Harder layouts also require more planning, so the strata alone cannot establish that the planner caused the failures.

The corner is different. The unlearned MAPush path follower already delivered 95.31% on the small development panel. At 16M the learned version scored 90.00% on that same panel. On the full test it reached the exit column in 99.68% of episodes and lost 7.53 percentage points after entry. A useful follow-up is to constrain the learned offset during the final turn and compare it directly with zero offset.

### Residual RL is sensitive to what it is asked to correct

The [original residual RL method](https://arxiv.org/pdf/1812.03201) adds a learned correction to a fixed controller. We verified that zero correction reproduces each prior exactly, corrections use the intended world direction, clipping matches the action bounds, overridden commands are excluded and the trainable actor changes. This is a **residual PPO adaptation**. The paper used a TD3 variant. A claim about the original optimizer would require a separate implementation.

Our routed prior alone delivered 46.27% on the doorway. Adding residual PPO gained 17.58 points [15.74, 19.43]. The remaining limitation is visible in the actions. Each correction can change a coordinate by at most 0.5. On the routed prior's development trajectories, matching our contact rule would require a larger correction on **41.85% of far and 24.06% of near** live, non-overridden pre-entry robot decisions. The team may still find a different sequence of actions that delivers the crate.

The contact rule first positions distant robots, switches to the frozen pusher near the crate, and eventually releases the temporary target. Substituting that prior while keeping the residual network, selected rate, seeds and schedule fixed gained **28.65 points [27.08, 30.22]**. Of this gain, 17.42 points came from fewer failures before entry and 11.23 from fewer failures after entry. The learned correction adds 1.02 points [0.56, 1.48] over the contact rule itself. On the corner the routed prior was already strong at 96.50% versus 95.81% with residual PPO. [Action checks](../results/matched/tables/probes.csv) · [Paired contrasts](../results/matched/tables/contrasts.csv)

### DAgger inherits much of its performance from the teacher

[DAgger](https://arxiv.org/pdf/1011.0686) asks the teacher how to act in states reached by the student. Each student gets direct action labels even when the team eventually fails. We trained a separate expert-only student for every teacher, holding the learning rate, model, missions, labels retained and optimizer work fixed. Each doorway student received 4,848,000 labeled examples per seed. Each corner student received 4,800,000.

| Teacher | Teacher delivery | Teacher-only cloning | DAgger | DAgger minus cloning [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Doorway, scripted approach and true crossing | 73.38 | 70.15 | 69.64 | −0.51 [−3.97, 2.94] |
| Doorway, local contact rule | 91.48 | 90.41 | 91.12 | +0.71 [−1.02, 2.45] |
| Corner, redirected pusher | 96.50 | 96.85 | 96.89 | +0.03 [−0.81, 0.88] |

For the original doorway student, action error on its own development trajectories decreased from 0.321 to 0.279 with aggregation. For the contact student it fell from 0.147 to 0.136. Neither change establishes a delivery advantage. The stronger teacher gives both students a much better approach. The contact teacher also depends on information closer to the student's local inputs. On the corner, a simple geometry-dependent rule is already easy to imitate. **These experiments support the value of a strong teacher. They cannot isolate a reliable delivery gain from aggregation.**

### The recovery gate rarely fires under the shared training mix

The GRU scored just 0.012 points above the unmodified controller [−0.010, 0.034]. On matched healthy and immediate-opposition starts at step 100, the detector’s AUROC was 0.591. Among nearby robots in pairs still active in both episodes, the GRU enabled the gain on 0.13% of opposing cases and 0.02% of healthy cases. The comparison excludes the replaced robot. The earlier 8M run activated the gain on 47.77% and 52.78% respectively. The old sampler deliberately assigned 40% of batches to immediate opposition. The matched sampler assigned 436 of 2,020 doorway batches, or 21.6%. This shift could change the gate's calibration. Several training conditions changed together, so a paired sampler ablation is needed to attribute the difference. [Detection results](../results/matched/tables/detection.csv) · [Earlier study](benchmark-results.md)

| Doorway controller at 16M | Healthy | Immediate opposition | Overall |
| --- | ---: | ---: | ---: |
| Fixed contact rule | 95.46 | 73.65 | 91.48 |
| Fixed 1.6× gain near the crate | 95.17 | **80.52** | 91.94 |
| Our GRU | 95.46 | 73.75 | 91.49 |
| Contact residual PPO | **96.34** | 76.80 | **92.51** |

The contact residual beats fixed gain by 1.17 points on healthy missions [0.71, 1.63] and loses 3.73 on immediate opposition [−4.23, −3.22]. Its overall advantage on the held-out schedules is uncertain at +0.43 [−0.39, 1.24]. The door remains a good research problem because the best controller depends on the failure condition.

## What we can claim and what to test next

A decentralized contact controller built around the pretrained pusher substantially improves doorway delivery across multiple learning methods. Residual learning can refine it. The present GRU has not demonstrated useful selective recovery under the shared curriculum. On the corner, straightforward imitation is a strong reference.

For the next experiment, keep the contact controller fixed and vary only immediate-opposition sampling and the presence of the learned gate. Give all methods the same sampling alternatives and select thresholds on development data. Compare against the fixed 1.6× rule, contact residual and a memoryless gate. Require a positive paired lower bound over fixed gain on immediate opposition and a healthy lower bound above −1 point relative to contact residual. For broader convergence claims, continue all doorway competitors to prespecified 20M and 24M endpoints with the same optimizer states. Keep the original 16M scores visible. A separate test on previously unseen layouts would strengthen a transfer claim.

## Fairness and limits

* All 12 method and setting combinations had three actor rates and two tuning seeds, each at 25 batches. The corrected search used 72 valid trials, plus the 12 invalidated MAPush trials as engineering overhead. The GRU tied on all rates and took the predeclared default. The search covers learning rate only. [Trial scores](../results/matched/tables/search.csv)
* The main experiment comprised 60 fresh fits and 15 additional teacher-only controls. The nominal schedules were 11,998,800 and 15,998,400 doorway steps and exactly 12M and 16M corner steps. Every primary endpoint includes 528 doorway or 704 corner test rows plus 48 or 64 held-out rows, each with 100 shared starts. Controls were evaluated at 16M. This totals 8,832,000 endpoint episodes. The two stability panels add 983,040 development episodes.
* Scheduled steps include supervision and padding. Plain MAPPO resets completed lanes. Other policies stop receiving credit at delivery. For example, average active doorway steps at 16M were 16.00M for plain MAPPO, 13.03M for MAPush, 12.71M for routed residual PPO and 10.49M for contact residual PPO. Actual update counts, prior engineering, teacher access, privileged training signals and compute differ. [Exposure and update counts](../results/matched/tables/updates.csv)
* Intervals use five paired training seeds conditional on this manifest and one shared pretrained pusher. Fixed rules have one set of deterministic outcomes. The intervals do not measure new-layout or pretraining uncertainty and have no multiplicity correction. We report the implemented adaptations on this benchmark. No result directly ranks the original publications.
