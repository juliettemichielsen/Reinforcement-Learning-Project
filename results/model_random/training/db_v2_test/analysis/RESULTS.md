# Database-trained MAPPO under directional actuator noise

The four-robot open-floor test contains 45,000 rollouts across nine policies, four held-out missions, 50 scenes per mission and 25 conditions. The independent training replicate is the seed. Comparisons pair seeds 0, 1 and 2.

![Delivery rates and paired contrasts](section7_db_v2_directional_noise.png)

| Training arm | No added angular noise | Angular noise | Delivery loss (pp) |
| --- | ---: | ---: | ---: |
| Control | 25.33% | 24.37% | 0.96 |
| Jitter | 21.33% | 20.62% | 0.71 |
| Persistent | 19.83% | 20.01% | -0.18 |

Angular delivery averages approach, first contact and 50% progress across both angle bounds, all three holds and both background noise levels. It includes scenes where the angular fault did not trigger.

## Paired contrasts

| Outcome | Arm vs. control | Mean (pp) | Exploratory 95% t interval (pp) |
| --- | --- | ---: | ---: |
| Delivery under noise | Jitter | -3.75 | [-9.01, +1.51] |
| Delivery under noise | Persistent | -4.36 | [-15.80, +7.08] |
| Delivery loss reduction | Jitter | +0.25 | [-2.90, +3.40] |
| Delivery loss reduction | Persistent | +1.14 | [+0.12, +2.16] |

Delivery loss is each policy's nominal delivery rate minus its angular delivery rate. Positive contrasts favor the noise-trained arm. These intervals use three matched training seeds and carry no adjustment for multiple comparisons.

## Angular fault exposure

| Onset condition | Control | Jitter | Persistent |
| --- | ---: | ---: | ---: |
| Approach | 100.0% | 100.0% | 100.0% |
| First crate contact | 100.0% | 100.0% | 100.0% |
| 50% progress | 39.8% | 33.3% | 33.0% |
| 80% progress | 0.0% | 0.0% | 0.0% |

[Seed-level differences](matched_seed_statistics.csv) · [Exposure counts](stage_exposure.csv)
