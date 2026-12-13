# Longer MAPPO training and decentralized recovery

**13 December 2026 · Juliette’s crate transport benchmark · 120 GCP training runs**

[Explore 32 checkpoints and final scores](../results/longrun/tables/learning.html) · [Seed-level results](../results/longrun/tables/seeds.csv) · [Reproduction and deployment](../experiments/longrun/README.md) · [Evaluation protocol](../experiments/longrun/PROTOCOL.md)

**Use the optimized 20-epoch MAPPO implementation for the primary baseline.** At fixed optimizer work, the faster collector and training loop cut a full round from 33.84 to 27.73 seconds in the doorway and from 36.62 to 14.62 seconds in the corner. Four epochs with corrected action scoring are useful for fast experiments. The corner results vary too much to establish equivalent performance, especially on long crates.

**Use the GRU controller for overall doorway delivery.** It achieved 93.33% across the test missions and 90.44% on the separately scored held-out schedules. It beat the stronger fixed rule by 1.40 percentage points overall. The difference under immediate opposition alone was just 0.51 points and the interval includes zero. The evidence for recognizing a fault from local history is weak.

**Use DAgger for overall corner delivery.** It reached 96.98%, including 96.37% with the long crate. Immediate opposition remains a weakness. On that slice, four-epoch MAPPO with corrected scoring reached 81.34% versus DAgger’s 77.59%.

## How to interpret the baseline comparison

The supported claim is higher average delivery on these missions **at the tested budget**. On doorway, the GRU beat the MAPush adaptation by 40.95 points [40.20, 41.69] and residual RL by 35.98 points [34.18, 37.79]. Both baselines were still improving. These gaps compare the implementations and training recipes as evaluated. The GRU has a structured contact rule, a different training mix, and auxiliary labels. The experiment cannot attribute the entire gap to recurrence or predict the eventual performance of a tuned baseline.

The MAPush adaptation scored 0.83 points above plain MAPPO on the doorway [−3.73, +5.38]. Residual RL scored 5.79 points above it [+2.25, +9.33]. On the corner both passed the late stability test and exceeded plain MAPPO. Check the adaptations and give each method an equal tuning budget on development data before making broader claims. A fair extension could compare matched 12M and 16M milestones using the same stability rule, including the proposed controller and plain MAPPO. Report the 8M results even if longer training changes the ordering.

## 1. Does additional training settle the comparison?

The original short runs could support a matched-budget comparison. They could not show whether improvement had stopped. We quadrupled the scheduled budget to 7.92 million environment steps in the doorway and 8 million in the corner. We recorded 32 snapshots from each seed. For all 60 earlier full-budget non-plain models, the corresponding 2M snapshot exactly reproduced the archived weights. The new plain implementation has its own training trajectories.

![Four development curves with the last two windows highlighted](../results/longrun/tables/curves.png)

**15 of 24 method–task combinations met the late stability criterion.** Two were still improving and seven were inconclusive. On each seed, we subtracted mean development delivery at checkpoints 25–28 from the mean at 29–32. A method passed only when the entire two-sided 95% Student interval over five differences lay within ±2 percentage points. The margin and fixed panel were set before scoring these curves. The development panel is deliberately small and emphasizes early faults. Its scores differ from the full benchmark.

| Development delivery (%) | 2M | 4M | 6M | 8M | Late change, 95% interval (points) | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| Doorway · MAPPO 20 | 58.20 | 56.56 | 56.09 | 56.25 | +0.08 [−1.50, +1.66] | Stable |
| Doorway · MAPPO 4 | 59.14 | 58.05 | 58.52 | 57.27 | −0.02 [−1.44, +1.40] | Stable |
| Doorway · MAPPO 4, pre-tanh | 59.61 | 59.61 | 58.28 | 60.86 | +1.58 [−0.33, +3.50] | Inconclusive |
| Doorway · MAPush adaptation | 43.12 | 46.25 | 49.38 | 53.36 | +2.58 [+0.59, +4.57] | Rising |
| Doorway · Residual RL | 56.80 | 60.39 | 60.16 | 63.12 | +1.66 [+0.23, +3.09] | Rising |
| Doorway · Learned contact | 86.95 | 86.95 | 86.88 | 86.80 | +0.20 [−0.13, +0.52] | Stable |
| Doorway · GRU recovery | 87.11 | 88.20 | 88.59 | 89.06 | −0.14 [−0.89, +0.62] | Stable |
| Corner · MAPPO 20 | 68.67 | 71.33 | 86.25 | 78.36 | +4.43 [−8.38, +17.25] | Inconclusive |
| Corner · MAPPO 4 | 75.62 | 71.80 | 61.17 | 54.69 | −6.78 [−20.81, +7.26] | Inconclusive |
| Corner · MAPPO 4, pre-tanh | 64.69 | 72.50 | 70.47 | 66.33 | −0.59 [−5.69, +4.51] | Inconclusive |
| Corner · DAgger | 95.94 | 96.33 | 96.17 | 95.62 | −0.16 [−0.81, +0.50] | Stable |

The late change averages four snapshots on each side. The 6M and 8M columns are individual checkpoints. Plain corner MAPPO reached 65.00% to 94.67% on the full test depending on seed. The final mean hides very different policies. Selecting the best seed or the peak at 6M would overstate reliability.

**Suggested paper wording.** We compare final policies at equal scheduled interaction budgets and separately assess late training stability. Doorway 20-epoch MAPPO, doorway GRU recovery and corner DAgger met our prespecified stability criterion. Corner MAPPO remained unstable across seeds. We do not claim that all methods converged, or that any policy is optimal.

[All stability tests, including the 4M to 8M difference](../results/longrun/tables/stability.csv) · [Per-snapshot delivery](../results/longrun/tables/curves.csv) · [2M weight checks](../results/longrun/tables/prefix.csv)

## 2. What actually sped up MAPPO?

The [research trainer](../experiments/longrun/plain.py) packs the VMAS contacts, reward and reset operations into batch tensors. Successful lanes restart immediately. It retains the original shared actor, centralized critic, warm start, reward scaling, fault mask, GAE and KL stopping threshold. The execution path and minibatch order differ from TorchRL’s collector. We checked full noisy trajectories, rewards and 44 lane resets across both tasks, compared GAE to TorchRL and verified the PPO loss and gradients on matched inputs.

The shared `experiments.database.train --fast` command reuses this vectorized physics code with the original TorchRL optimizer, checkpoint format, and episode handling. The timing table below measures the research implementation, which also uses a dense optimizer loop and ends each rollout at its batch boundary. The shared command bootstraps unfinished episodes like the stock trainer. The two commands can produce different learning curves.

### Shared trainer on the Mac

We timed the entire `python -m experiments.database.train` process with and without `--fast` on commit `738ff11`. Each pair used the same seed, mission, and update count. We alternated order for six pairs per task, used one CPU thread, left the KL guard disabled, and included process startup and the final checkpoint write. The machine had other work running. These short tests measure one full round. They cannot predict the total time of a multi-hour run.

| Task | Frames and updates | Stock median, range in seconds | Fast median, range in seconds |
|---|---|---:|---:|
| Doorway, 8 robots | 9,900 and 180 | 8.71 [8.28, 9.09] | 7.39 [6.71, 8.36] |
| Corner, 4 robots | 10,000 and 200 | 12.28 [11.15, 13.36] | 6.44 [6.01, 7.70] |

All [12 pairs](../results/longrun/tables/cli_time.csv) were faster with the flag. A separate corner profile put most stock collection time in VMAS physics. The stock evaluator loaded a policy from the fast trainer. Replay tests compare observations, rewards, deliveries, masks, and episode boundaries for both team sizes.

### Research trainer on GCP at fixed optimizer work

Six paired CPU timing trials per task alternated the original and optimized implementations. Each trial timed collection and advantage calculation, then both optimizers processed the same minibatches. The fixed-work clock excludes early stopping. Times are means in seconds per round on the same GCP machine.

| Task | Fixed updates | Original | Optimized | Speedup |
|---|---:|---:|---:|---:|
| Doorway | 180 | 33.84 | 27.73 | **1.22×** |
| Doorway | 36 | 13.78 | 7.63 | **1.81×** |
| Corner | 200 | 36.62 | 14.62 | **2.51×** |
| Corner | 40 | 26.81 | 5.11 | **5.24×** |

Collection fell from 8.82 to 2.64 seconds in the doorway and 24.38 to 2.77 seconds in the corner. Optimizer time at 180 doorway minibatches stayed around 25 seconds. The main improvement comes from the collector. The optimized path was faster in all six pairs at each cap. [Matched timings](../results/longrun/tables/equal_work.csv)

### Learning changes under the real KL guard

MAPPO samples a force command and compresses it with tanh to keep it within the allowed range. Near the limit, multiple sampled values can round to the same stored command. The original sampling operation scores the original draw, but evaluation can recover only an approximate inverse from that bounded command. In one corner probe the measured KL was 0.0532 before any optimizer step, already above the guard’s 0.03 cutoff.

The pre-tanh variant saves the original draw and evaluates both policy densities there. The same transform cancels in the ratio. It still sends the bounded action to the simulator. In ten paired probes, all initial discrepancies fell to zero while observations, advantages and returns matched. This removes a numerical reason to skip an update. It does not ensure better policies.

| Task and cap | Mean time per seed | Mean accepted updates | Zero-update rounds / 4,000 | Test delivery | Short crate | Long crate |
|---|---:|---:|---:|---:|---:|---:|
| Doorway · 20 | 183.0 min | 51,674 | 404 | 51.56% | — | — |
| Doorway · 4 | 96.0 min | 18,867 | 195 | 51.25% | — | — |
| Doorway · 4, pre-tanh | 91.5 min | 24,894 | 0 | 51.19% | — | — |
| Corner · 20 | 147.8 min | 67,080 | 1,150 | 77.54% | 77.17% | 78.65% |
| Corner · 4 | 79.3 min | 25,166 | 283 | 68.88% | 76.17% | 47.01% |
| Corner · 4, pre-tanh | 68.0 min | 25,740 | 0 | 78.20% | 85.87% | 55.19% |

These are guarded training times summed over collection and optimization. The concurrent CPU workload varied, so use the paired timings above for code speed. Four epochs with pre-tanh scoring took roughly half the training time. Compared with the 20-epoch control its mean delivery changed by −0.37 points [−6.22, +5.48] in the doorway and +0.66 [−17.46, +18.78] in the corner. Neither interval establishes equivalent accuracy.

**Why the corner comparison is fragile.** Three quarters of corner test rows use the short crate. The four-epoch pre-tanh policy gained 8.70 points there and lost 23.46 on the long crate. It reached the turn on just 67.46% of long-crate missions, versus 91.79% for 20 epochs. The first failure to investigate is getting the long crate to the turn. The difference is noisy across seeds. We did not test 20 epochs with pre-tanh scoring, so its effect at that cap remains unknown.

[Training times](../results/longrun/tables/timing.csv) · [Actual actor and imitation updates](../results/longrun/tables/updates.csv) · [Pre-update KL probes](../results/longrun/saturation.csv)

## 3. Full comparison on the original missions

Each cell is percent delivered by the deadline. Each trained result is the mean of seeds 0–4. Fixed methods are deterministic controls scored once on the same starts. The original corner teacher is also the local routing rule. Recovery was developed for the doorway only.

| Method | Doorway test | Doorway held out | Corner test | Corner held out |
|---|---:|---:|---:|---:|
| Optimized plain MAPPO, 20 epochs | 51.56 | 35.46 | 77.54 | 81.05 |
| Optimized plain MAPPO, 4 epochs | 51.25 | 36.71 | 68.88 | 71.49 |
| Optimized plain MAPPO, 4 epochs with pre-tanh ratio | 51.19 | 36.27 | 78.20 | 80.14 |
| Original script | 57.05 | 37.56 | 79.72 | 89.44 |
| Original teacher | 73.38 | 51.83 | 96.50 | 98.61 |
| Fixed local routing | 46.27 | 34.23 | 96.50 | 98.61 |
| MAPush adaptation | 52.39 | 39.27 | 91.35 | 94.20 |
| Residual RL adaptation | 57.35 | 43.08 | 95.48 | 97.32 |
| Direct cloning | 66.85 | 48.70 | 96.46 | 98.66 |
| DAgger, original teacher | 69.62 | 50.79 | **96.98** | **99.20** |
| Hierarchical cloning, full budget | 56.66 | 38.27 | 96.39 | 98.70 |
| First learned handoff | 58.31 | 38.25 | 96.01 | 98.66 |
| Fixed tracking | 84.46 | 77.02 | — | — |
| Revised handoff | 84.72 | 75.49 | 95.68 | 98.62 |
| DAgger, contact teacher | 90.03 | 85.50 | — | — |
| Fixed contact | 91.48 | 87.83 | — | — |
| Learned contact | 91.75 | 88.25 | — | — |
| Fixed higher gain near crate | 91.94 | 88.27 | — | — |
| Current-input recovery | 92.71 | 89.38 | — | — |
| GRU with history cleared | 92.56 | 89.24 | — | — |
| GRU recovery | **93.33** | **90.44** | — | — |

**Where the methods break.** Doorway plain MAPPO failed before crossing on 46.19% of test episodes and after crossing on 2.24%. The MAPush adaptation lost 31.37% before crossing and 16.24% afterward. With the narrowest opening, MAPPO delivered 38.12%, original-teacher DAgger 56.76%, contact-teacher DAgger 87.33% and the GRU 91.72%. The teacher and the contact strategy matter. The contrast between two DAgger teachers is much larger than the gain from training the same teacher longer.

The corner has a different failure pattern. DAgger reached the turn on essentially every mission and beat fixed routing by 0.47 points [+0.22, +0.73]. Under immediate opposition it trailed pre-tanh MAPPO by 3.75 points [−5.94, −1.56]. There is no single winner across all fault schedules.

[All conditions](../results/longrun/tables/summary.csv) · [Paired differences](../results/longrun/tables/contrasts.csv)

## 4. Three questions about learned recovery

### Can a decentralized policy reuse a pretrained pusher?

**Yes, on these two task slices.** Each robot estimates the direction to a temporary goal, moves into position, lets the frozen pusher act close to the crate, and switches back to the real goal using its own sensor readings. Replacing scripted near-crate pushing with the frozen actor raised fixed doorway delivery from 84.46% to 91.48%. Learning a goal correction and release added 0.27 points [+0.19, +0.35] over fixed contact. The direct structural change explains most of the advantage. Fixed routing also delivered 96.50% on corners. All results share the same pretrained pusher where one is used.

### Can a robot infer opposition from its own history?

**Only weakly in this experiment.** The [recovery network](../experiments/longrun/recovery.py) uses a 32-unit GRU. Every ten steps each robot sees local features, its nominal action, its own previous command, release state and time. A detector estimates whether an opposing force is active. A policy head learns a correction to the detector’s decision about when to increase push strength. A centralized value network and true labels for the auxiliary detector are available during training. The deployed actor receives neither.

The test pairs each immediate-opposition episode with a healthy twin. At each probe, exclude the replaced robot on both sides and include only pairs still active in both runs. At step 100 this gives an average of 32,396 matched robot observations per GRU seed. The uncertainty unit remains the training seed.

| Detector | AUROC at 50 | AUROC at 100 | AUROC at 150 | True positive at 100 | False positive at 100 |
|---|---:|---:|---:|---:|---:|
| GRU | 0.580 | 0.569 | 0.496 | 1.87% | 1.15% |
| Current-input model | 0.578 | 0.595 | 0.537 | 6.56% | 2.98% |
| GRU with history cleared | 0.580 | 0.545 | 0.478 | 5.03% | 4.69% |

At the primary probe, the GRU’s AUROC interval is [0.536, 0.602]. Chance is 0.5. The detector at its fixed 0.5 threshold misses most opposing faults. The policy can depart from that threshold. At step 100 it raised gain on 52.77% of eligible nearby healthy observations and 47.77% under opposition. It may be responding to the stage of a push or local contact conditions. These measurements do not demonstrate reliable diagnosis. Later probes also select for slower episodes. [Detection data](../results/longrun/tables/detection.csv)

### Can learned recovery outperform the hand-designed rule without sacrificing healthy delivery?

**Yes overall. The targeted opposition test remains inconclusive.** The controller learns a binary decision over a specified recovery action. When near the crate it may multiply the nominal command by 1.6 and clip each component to the action bounds. It does not invent a new force direction. A development-only sweep selected the gain. The fixed rule applies it whenever near, including the first ten steps. Learned decisions start at step 10. The feedforward gate keeps the underlying contact controller’s release state. Clearing the GRU removes both hidden state and previous action.

| Doorway policy | All test | Healthy | Immediate opposition | Two scheduled faults |
|---|---:|---:|---:|---:|
| Fixed contact | 91.48 | 95.46 | 73.65 | 91.55 |
| Fixed higher gain | 91.94 | 95.17 | 80.52 | 90.50 |
| Current-input recovery | 92.71 | 95.98 | 79.83 | 91.96 |
| GRU with history cleared | 92.56 | 95.96 | 77.62 | 92.27 |
| GRU recovery | 93.33 | 96.45 | 81.03 | 92.51 |

Against the original fixed contact rule, GRU recovery gained 7.38 points [+6.52, +8.25] under immediate opposition. The stronger fixed rule captures most of that gain. Against it, the GRU gained 1.40 points [+1.13, +1.66] on test, 2.17 [+1.50, +2.84] on held-out schedules and 1.29 [+1.05, +1.52] on healthy missions. The immediate-opposition difference was +0.51 [−0.36, +1.38]. Healthy performance cleared the −1 point tolerance. The required positive lower bound for opposition was missed.

The GRU beat the separately trained current-input gate by 0.62 points [+0.34, +0.90] overall. Clearing the same GRU’s history reduced delivery by 0.77 points [−0.03, +1.57]. The two networks also differ in architecture. The evidence supports learned control of push strength more clearly than a causal claim about memory.

## 5. What to test next

1. **The plain baseline.** Complete the missing 20-epoch, pre-tanh experiment. On the corner, track short and long crates separately throughout training. Include the 20-epoch baseline in every comparison. If the turn-entry failure persists, test balanced sampling of both lengths as a separate training change.
2. **The recovery mechanism.** Match the higher-gain control’s first eligible action to step 10. Compare against an elapsed-time and distance-only gate, then train the GRU without detector supervision. Replay each detector on identical logged trajectories to separate information in memory from the states each controller visits.
3. **The transfer claim.** Freeze the chosen rules, use new layout seeds, vary fault onset, and repeat with independently pretrained pushers. The current test and held-out schedules were already examined in the [previous study](../experiments/handoff/PROTOCOL.md). They cannot serve as fresh confirmation of a new method.

### Scope and audit

This extension covers all trainable methods in the full doorway and corner handoff comparison, including full-budget hierarchical cloning, plus direct cloning, MAPPO ablations and doorway recovery. The earlier open-floor, waypoint, random-code and discrete-skill screening runs were outside this comparison. The benchmark’s existing adverse-force definitions were kept unchanged. MAPush and residual RL are adaptations to this simulator. No result here establishes superiority over every published implementation.

Training scheduled 954.4 million environment steps on the GCP CPU instance. Expert collection counts against the budget. Plain MAPPO resets completed lanes, other methods retain inactive lanes, and recovery deliberately oversamples opposition. Live experience, teacher access, rewards, updates and clock time therefore differ. The scorer audited 983,040 development episodes and 8,217,600 new endpoint episodes. Endpoint evaluation used one batch of 100 per mission, with 528 test and 48 held-out doorway rows and 704 test and 64 held-out corner rows per policy. Scores use final checkpoints and equal mission weights.

Intervals describe training-seed variation on this fixed benchmark and shared initialization. They are descriptive, with no correction for multiple comparisons. The paired analyses matched training seed by index. The fixed controls have no training seeds. All policy snapshots, raw scores and logs were verified by SHA-256 on the Mac. The GCP instance was stopped. Its disk retains the latest optimizer and replay states.
