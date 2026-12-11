# Geometry-aware angular-noise analysis

Verified evaluation episodes: **105,600**.

## Nominal delivery and contact-stage robustness

| Environment | Training arm | Nominal success (%) | Contact hold-1 loss (pp) | Contact hold-75 loss (pp) | Hold-75 exposure (%) |
|---|---|---:|---:|---:|---:|
| open | control | 72.00 | 3.00 | 3.00 | 100.00 |
| open | jitter | 69.00 | 1.00 | 0.00 | 100.00 |
| open | persistent | 68.00 | 5.00 | 2.00 | 100.00 |
| open | reference | 75.00 | 5.00 | 0.00 | 100.00 |
| doorway | control | 28.67 | 1.92 | -1.17 | 100.00 |
| doorway | jitter | 28.08 | 1.50 | -2.08 | 100.00 |
| doorway | persistent | 27.58 | 3.08 | -1.92 | 100.00 |
| doorway | reference | 25.00 | 0.00 | -1.67 | 100.00 |
| corner | control | 39.85 | 0.30 | 1.95 | 100.00 |
| corner | jitter | 43.70 | 0.55 | 1.95 | 100.00 |
| corner | persistent | 41.85 | 0.50 | 1.95 | 100.00 |
| corner | reference | 44.00 | 0.75 | 3.50 | 99.50 |

## Unseen persistent disturbance: hold 75

Positive fault-cost reduction means less loss than the matched control.

| Environment | Event | Training arm | Cost reduction (pp) | 95% interval |
|---|---|---|---:|---|
| open | contact | jitter | 3.00 | [-0.40, 6.40] |
| open | progress:0.5 | jitter | -1.00 | [-6.19, 4.19] |
| open | progress:0.8 | jitter | 0.00 | [0.00, 0.00] |
| open | contact | persistent | 1.00 | [-1.78, 3.78] |
| open | progress:0.5 | persistent | 2.00 | [-1.40, 5.40] |
| open | progress:0.8 | persistent | 0.00 | [0.00, 0.00] |
| doorway | contact | jitter | 0.92 | [-3.08, 4.91] |
| doorway | door_entry | jitter | -0.00 | [-1.10, 1.10] |
| doorway | door_straddle | jitter | -0.17 | [-1.18, 0.84] |
| doorway | contact | persistent | 0.75 | [-1.63, 3.13] |
| doorway | door_entry | persistent | 0.75 | [-1.20, 2.70] |
| doorway | door_straddle | persistent | -0.17 | [-0.76, 0.42] |
| corner | contact | jitter | -0.00 | [-1.82, 1.82] |
| corner | turn_entry | jitter | 0.65 | [-1.39, 2.69] |
| corner | turn_mid | jitter | -0.15 | [-0.43, 0.13] |
| corner | contact | persistent | -0.00 | [-2.23, 2.23] |
| corner | turn_entry | persistent | 0.70 | [-3.37, 4.77] |
| corner | turn_mid | persistent | -0.15 | [-0.79, 0.49] |

## Figures

![Nominal delivery](nominal_success.png)

![Fault cost](fault_cost.png)

![Normalized delay](capped_delay.png)

![Actual exposure](fault_exposure.png)

## Interpretation limits

- Evaluation angle is fixed at ±90°; hold 75 was unseen during fine-tuning.
- Paired contrasts use five training seeds; intervals are exploratory t intervals, not 105,600 independent observations. Reference has one checkpoint and no interval.
- Fault cost and delay compare each policy to its nominal twin. Positive loss is worse.
- All cases, including untriggered ones, remain in the unconditional metrics. Exposure is shown separately; low exposure is not necessarily robustness.
- Geometries use different mission banks, horizons and initializers. Cross-geometry differences are descriptive; contact is the shared named milestone.
- Normalized delay divides capped delay by the 300/500-action deadline.
- Native Gaussian background strata are available in every CSV (background column).
- Persistence contrasts subtract hold 1 from hold 15 or 75. In interaction.csv, negative differences mean persistent training reduces the persistence penalty relative to jitter training; these are exploratory paired differences of differences.
- No new training or rollouts were performed by this analysis.
