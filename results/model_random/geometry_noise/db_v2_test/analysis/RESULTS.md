# Geometry-aware angular-noise analysis

Verified evaluation episodes: **69,600**.

## Nominal delivery and contact-stage robustness

| Environment | Training arm | Nominal success (%) | Contact hold-1 loss (pp) | Contact hold-75 loss (pp) | Hold-75 exposure (%) |
|---|---|---:|---:|---:|---:|
| open | control | 66.67 | 3.33 | -1.67 | 100.00 |
| open | jitter | 63.33 | 1.67 | -5.00 | 100.00 |
| open | persistent | 66.67 | 6.67 | 3.33 | 100.00 |
| open | reference | 66.67 | 5.00 | -1.67 | 100.00 |
| doorway | control | 32.78 | 1.53 | 0.28 | 100.00 |
| doorway | jitter | 33.19 | 0.28 | -0.83 | 100.00 |
| doorway | persistent | 32.36 | -0.56 | -0.28 | 100.00 |
| doorway | reference | 31.11 | 1.53 | -1.11 | 100.00 |
| corner | control | 58.75 | 0.31 | 0.42 | 100.00 |
| corner | jitter | 51.67 | 0.10 | 3.44 | 100.00 |
| corner | persistent | 60.62 | 0.00 | 3.65 | 100.00 |
| corner | reference | 58.02 | 0.62 | 4.06 | 100.00 |

## Unseen persistent disturbance: hold 75

Positive fault-cost reduction means less loss than the matched control.

| Environment | Event | Training arm | Cost reduction (pp) | 95% interval |
|---|---|---|---:|---|
| open | contact | jitter | 3.33 | [-3.84, 10.50] |
| open | progress:0.5 | jitter | 1.67 | [-5.50, 8.84] |
| open | progress:0.8 | jitter | 0.00 | [0.00, 0.00] |
| open | contact | persistent | -5.00 | [-17.42, 7.42] |
| open | progress:0.5 | persistent | -3.33 | [-10.50, 3.84] |
| open | progress:0.8 | persistent | 0.00 | [0.00, 0.00] |
| doorway | contact | jitter | 1.11 | [-7.69, 9.91] |
| doorway | door_entry | jitter | 0.28 | [-3.91, 4.46] |
| doorway | door_straddle | jitter | 0.00 | [0.00, 0.00] |
| doorway | contact | persistent | 0.56 | [-0.04, 1.15] |
| doorway | door_entry | persistent | -0.00 | [-3.73, 3.73] |
| doorway | door_straddle | persistent | -0.42 | [-2.49, 1.65] |
| corner | contact | jitter | -3.02 | [-10.23, 4.19] |
| corner | turn_entry | jitter | 0.00 | [-11.44, 11.44] |
| corner | turn_mid | jitter | 0.42 | [-0.77, 1.60] |
| corner | contact | persistent | -3.23 | [-9.55, 3.09] |
| corner | turn_entry | persistent | -2.40 | [-13.63, 8.84] |
| corner | turn_mid | persistent | -1.15 | [-4.98, 2.68] |

## Figures

![Nominal delivery](nominal_success.png)

![Fault cost](fault_cost.png)

![Normalized delay](capped_delay.png)

![Actual exposure](fault_exposure.png)

## Interpretation limits

- The evaluation angle bound is ±90°. Hold 75 was unseen during fine-tuning.
- Paired contrasts use 3 training seeds, with exploratory t intervals across seeds.
- Each environment has 3 plain MAPPO reference checkpoint(s).
- Fault cost and delay compare each policy to its nominal twin. Positive loss is worse.
- All cases, including untriggered ones, remain in the unconditional metrics. Exposure is shown separately; low exposure is not necessarily robustness.
- Geometries use different mission banks, horizons and initializers. Cross-geometry differences are descriptive; contact is the shared named milestone.
- Normalized delay divides capped delay by the 300/500-action deadline.
- Native Gaussian background strata are available in every CSV (background column).
- Persistence contrasts subtract hold 1 from hold 15 or 75. In interaction.csv, negative differences mean persistent training reduces the persistence penalty relative to jitter training; these are exploratory paired differences of differences.
- No new training or rollouts were performed by this analysis.
