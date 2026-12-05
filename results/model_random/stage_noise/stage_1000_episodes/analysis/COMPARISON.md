# Stage-dependent angular noise (1,000 evaluation cases)

Matched bank: 1 layout seeds, 20 scenes per seed, horizon 900, post-onset delivery window 300.

## Primary persistence contrast: ±90°, hold 75 versus hold 1

| Policy | Stage | Common n | Extra delay (actions, pooled) | Equal-seed effect | 95% interval |
|---|---|---:|---:|---:|---|
| baseline | approach | 3 | 0.00 | 0.00 | NA |
| baseline | contact | 3 | -4.67 | -4.67 | NA |
| baseline | transport50 | 3 | 2.33 | 2.33 | NA |
| baseline | goal80 | 3 | 2.00 | 2.00 | NA |
| type_side_s201 | approach | 3 | 0.00 | 0.00 | NA |
| type_side_s201 | contact | 3 | 2.33 | 2.33 | NA |
| type_side_s201 | transport50 | 3 | 13.00 | 13.00 | NA |
| type_side_s201 | goal80 | 3 | 0.67 | 0.67 | NA |

![Eligibility](stage_eligibility.png)

![Persistence and delay](persistence_sensitivity.png)

![Delivery loss](stage_success_loss.png)

![Progress recovery](progress_recovery.png)

## Interpretation

- Every contrast is candidate minus reference; positive means more impairment.
- Eligibility requires a healthy milestone early enough for 300 post-onset actions.
- Common subsets contain scenes eligible for all four stages within a policy. Policy contrasts intersect eligible scenes across both policies; their trigger times may differ.
- Common subsets describe eligible scenes rather than the entire layout population.
- Progress loss is the healthy minus faulted normalized progress, expressed in percentage points.
- Pooled effects weight scenes equally; intervals use five nonempty layout means with equal seed weight.
- Pilot and empty or incomplete seed subsets have no interval. Intervals are descriptive for fixed checkpoints, not evidence across independent training runs; multiple contrasts are exploratory.
- Fault exposure can end early if delivery succeeds. No fault is injected into ineligible scenes.

## Juliette's doorway motivation

Doorway geometry imposes a bottleneck where directional precision and coordination may matter more. The existing healthy results motivate a future matched test of angular persistence before, during and after passing through the opening. They are separate reference observations, not stage-noise outcomes.

| Door width | Straight reward (%) | Path reward (%) | Gain (pp) |
|---|---:|---:|---:|
| 0.90 | 63.75 | 70.50 | 6.75 |
| 0.60 | 42.75 | 53.50 | 10.75 |
| 0.45 | 32.25 | 38.25 | 6.00 |

Source: [Juliette's doorway branch](https://github.com/juliettemichielsen/Reinforcement-Learning-Project/tree/juliette/doorway).
