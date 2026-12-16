# Can a team recover after an unannounced failure?

Exploratory follow-up to the effort study. The fixed rear rule and comparison panel were defined before this analysis. Keep Juliette’s original 528 test and 48 held-out doorway rows separate from these added timing probes. Report healthy minus faulty delivery on paired episodes where all scheduled faults started. Include all-start delivery and trigger counts. Never choose parameters on those results.

## Common history experiment

Give every policy the unboosted local controller through step 109. On each reset seed, run a healthy twin, a closest robot losing drive and a closest robot opposing transport, with permanent onset at 55 or 85. Two simulations that differ only in the fault must have matching histories up to onset. All interventions for one condition must have matching histories, clock, observations, noise and victim up to the control decision at 110. Include clean and noisy missions. Only healthy and wrong-way are used to fit the new selector. Frozen is an unseen fault type for the selector. Use independent seeds for fitting and evaluation.

At 110 each robot chooses once whether to enable the existing rear rule until the deadline. No policy sees the schedule, affected robot, healthy twin, collision counts or privileged state. A decision time common to all episodes isolates post-fault changes. It does not demonstrate continuous detection. Compare no boost, unconditional rear boost, uniform boost, a learned history-based value predictor, the same predictor with only current observations and a classifier of opposition. The last three methods share local observations. Their targets differ. All follow the same positioning, actor, release, and 300-step budget. Only impose the 1.6× boost when eligible.

Fit a small network to paired continuations from identical histories. Predict the change from enabling rear effort relative to continuing nominally. Use a linear operating benefit in delivery-equivalent units, one for success plus 0.001 per saved step, 0.001 per wall-contact step avoided and a cost of 0.0002 per extra unit of squared actuation. This utility is a design choice for training only. Report each outcome separately. One centralized team target is available during training. Each local robot makes its own decision at evaluation, so mixed votes can produce outcomes not seen in the training forks. Use a shared model with an ensemble of three initialization seeds, no model selection. The diagnosis classifier enables effort when the mean sigmoid score exceeds 0.5.

## Interpretation

Primary recovery contrast is enabling rear effort versus continuing nominally under opposition, relative to the same change on healthy twins. Primary learned comparison is against unconditional rear effort. Keep improvements in overall delivery, fault-specific improvements, and reductions in drive distinct. Use all starts for scheduled delivery and cap failures at step 300. Report recovery after an observed setback separately.

A setback means being at least 0.03 simulator units farther from the final goal than the healthy twin at step 110, with both still active and the fault started. A catch-up requires ten consecutive observations within 0.015 of the moving nominal healthy twin’s remaining distance or better during steps 111–170, or delivery by step 170. Set remaining distance to zero on delivery. This criterion tracks goal distance, which can miss lateral maneuvers. It is distinct from clearing the wall and final delivery. Test the same analysis with 0.015 and 0.06 setback thresholds. All arms have the same eligibility before branching. Post-decision wall and drive metrics count only active steps from 110 onward. Report the fraction of scheduled episodes that experienced the fault and the affected robot’s identity match. Compute descriptive 95% intervals by resampling reset seeds with all their faults and continuations together.

One fixed pretrained actor. No changes to the manifest, existing score files or simulator. Do not infer deployable fault recognition from post-fault delivery. A subsequent randomized-onset trial with repeated local checks is needed to support that claim.

## Additional offline test

Before computing the selector contrasts, add a healthy-history control under opposition. For every robot, replay its step-110 permission bit from the healthy twin on its actual faulty trajectory. Keep current position, geometry and rear eligibility live. Compare against actual history only where both twins were active at 110. This checks whether the one-time decision benefits from the altered observations rather than merely selecting on layout. It does not remove all closed-loop responses to faults.

## Exploratory transfer to the original schedule

Use the same fitted value ensemble once at step 110 across the 576 original rows, with no parameter changes. Compare against the rear rule active from the start and the original unboosted policy. This follow-up was added after inspecting the timing experiment. Faults on event-based rows may begin after the decision. Report these separately from the common-history recovery experiment.
