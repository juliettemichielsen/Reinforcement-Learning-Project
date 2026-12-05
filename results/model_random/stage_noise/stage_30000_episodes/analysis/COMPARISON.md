# Stage-dependent angular noise (30,000 evaluation cases)

Matched bank: 5 layout seeds, 120 scenes per seed, horizon 900, post-onset delivery window 300.

## Primary persistence contrast: ±90°, hold 75 versus hold 1

| Policy | Stage | Common n | Extra delay (actions, pooled) | Equal-seed effect | 95% interval |
|---|---|---:|---:|---:|---|
| baseline | approach | 72 | -0.58 | -0.64 | [-2.01, 0.73] |
| baseline | contact | 72 | -0.64 | -0.13 | [-7.05, 6.78] |
| baseline | transport50 | 72 | 2.53 | 3.58 | [-10.44, 17.61] |
| baseline | goal80 | 72 | -0.29 | -0.26 | [-0.83, 0.31] |
| type_side_s201 | approach | 74 | 0.30 | 0.20 | [-1.06, 1.46] |
| type_side_s201 | contact | 74 | 0.14 | 0.08 | [-4.59, 4.75] |
| type_side_s201 | transport50 | 74 | 4.11 | 4.52 | [-1.23, 10.27] |
| type_side_s201 | goal80 | 74 | 0.34 | 0.46 | [-0.46, 1.38] |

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
