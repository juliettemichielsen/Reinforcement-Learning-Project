# Transfer and stability study · 14 December 2026

Freeze this plan before scoring. No changes to the benchmark, the 16M training directory or its selected rates. All individual comparisons use one CPU platform. The 4-robot corner policies are evaluated as trained, with no fitting on 8-robot data. No layout selection, early stopping or new tuning on endpoints.

## Phase 1

Score the fixed corner redirect and all five 16M fits of handoff, DAgger, teacher-only cloning and plain MAPPO. Use 100 attempts per mission on 704 test and 64 held-out rows for each team size. Reuse existing GCP scores for identical 4-robot checkpoints only after verifying provenance. Retain the same mission weights. Count scheduled attempts even if a fault never starts. Do not pool held-out or development data with test. Triples of layout, noise and reset seed identify healthy twins within a size. Report all-fault initiation coverage and the mean within-mission penalty conditional on every fault starting. Report immediate opposition separately.

Primary contrast on fault-assigned test missions is (handoff eight minus four) minus (DAgger eight minus four). Positive lower paired 95% bound supports stronger retention on this manifest. A higher absolute level requires a separate positive lower bound on handoff minus DAgger at eight. Require healthy delivery no more than one point lower at eight at the lower bound, and report any opposition trade-off. Show the results by the two reset seeds, with Student intervals across the five paired fits conditional on these starts. These rows alone cannot demonstrate transfer across arbitrary resets.

In addition, evaluate the handoff and DAgger on 24 fresh reset seeds, 100 starts per batch, four admissible geometry combinations, crossed noise, varying mirrors, healthy, frozen, random and opposing nearest robot from step zero and delayed permanent opposition. For equal fault fractions, include two opposing robots at eight against one at four. Keep both fault counts visible. Report paired differences across fits and reset clusters separately from the benchmark. Hold the team-size pilot out of the replication.

## Phase 2

Continue 30 matched fits from 16M through 20M and 24M. Doorway uses plain, MAPush, routed residual and contact residual. Corner uses handoff and DAgger. Match completed batch, weights, rate, random states, history, optimizer and demonstration storage to the original runs. Evaluate eight-row development snapshots every nominal 250k and all test and held-out missions at both milestones. Keep 16M and the doorway fixed rear score as references. Compare means of the last four versus preceding four development snapshots at both milestones and 20M to 24M test change using paired 95% Student intervals over seeds. All three intervals must fall within ±2 points for sustained stability. A plateau describes this budget. Do not silently continue beyond the cap. Track live and scheduled steps, optimizer updates, retained labels and elapsed training time separately. Report unresolved methods as such.

## Additional study requested December 15, after the 24M results

The original study remains frozen. Continue the three unresolved eight-robot doorway methods, plain MAPPO, MAPush and routed residual PPO. Preserve the five paired seeds per method, selected rates, optimizer states, training streams, benchmark and policy architectures. Each method advances in nominal 4M increments from 24M and stops independently.

Use only development missions for stopping. For each increment compare the last four versus preceding four development snapshots on the original eight-row panel. Also compare adjacent 4M endpoints on the 232 remaining development missions after excluding those eight rows and the 24 learning-rate selection rows, using 100 starts per mission. Both paired 95% Student intervals over five fits must lie inside ±2 delivery points in each of two consecutive increments. The earliest possible development plateau is 32M. Score the test and held-out splits separately at each milestone. Report the paired test change over the final increment separately, including any disagreement with development.

These are sequential empirical stability checks. Their intervals are pointwise, conditional on the selected missions and seeds. Repeated looks and method-specific training budgets limit inference. Retain equal-budget comparisons separately. If compute expires, mark unfinished methods as paused and preserve all complete updates and their optimizer state. No automatic paid restart.

## Follow-up for plain MAPPO and contact residual

On the Mac, continue plain MAPPO from the five partial fits after 36M. Re-evaluate 36M locally and score 40M and 44M. The 36M comparison was inconclusive, so both new increments must pass. The contact residual archive excluded optimizer and random states. Repeat those five fits locally from the original open-floor pusher with the locked rate, training schedule and seeds. Treat them as a separate replication. Evaluate this replication at 24M and apply the same checks at 28M and 32M, then every 4M if needed.

Stop each method at its first qualifying plateau or 44M, whichever comes first. A budget pause or the 44M limit alone does not establish a plateau. Use the same development panels, paired intervals and evaluation splits as above. Compare endpoints scored on the same platform. Preserve the original study directories.

## Supervision and recovery studies

These follow-up descriptions document the runs. The original transfer and stability plan above covers phases 1 and 2.

**Phase 3** retained 32,000, 128,000 or 512,000 examples per corner fit. Each fit used five initial expert batches and 395 subsequent batches. The controlled handoff collected additional switch labels while PPO trained. Compare it separately from the original handoff. Report queries, retained examples and scheduled steps as different quantities. The development target required four consecutive snapshots at or above 90% delivery. Retain runs that missed the target.

**Phase 4** used five open-floor pushers, seeds 7101 through 7105. Each controller saw six local observations and five prior commands at each decision. Train on paired continuations, repeat on states the first policy visited, and calibrate the detector on separate healthy episodes. Compare a history detector, a snapshot detector, shuffled history, progress, constant gain, fixed rear allocation, an ungated learner and an oracle. Only the oracle receives a fault indicator during execution.

Compare test and held-out results separately. The pilot contrasts use history-gated delivery minus the reference. The interaction subtracts the healthy change from the mean of early and late opposition changes. The pilot resamples both actors and reset groups. A fault-specific improvement requires a gain under opposition beyond the healthy gain. The ungated comparison is exploratory. The independent confirmation panel has separate reset seeds, geometries and onset times.

[Run guide](README.md) · [Interpretation](../../docs/results.md)
