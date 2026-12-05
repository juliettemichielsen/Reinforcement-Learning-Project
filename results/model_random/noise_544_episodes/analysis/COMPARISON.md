# Model-random comparison (544 rollouts)

Matched evaluation: 1 layout seed(s), 16 scenes per seed, delivery deadline 300, time cap 300.

## Early ±90° directional noise versus random replacement

| Policy | Mass | Healthy (%) | Direction (%) | Replacement (%) | Direction delay | Replacement delay |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 81.25 | 75.00 | 75.00 | 7.69 | 23.38 |
| type_side_s201 | 10 | 75.00 | 75.00 | 68.75 | 4.50 | 24.38 |

![Directional sensitivity](direction_sensitivity.png)

![Fault timing and delivery delay](fault_timing.png)

## Interpretation

- Positive success_drop_pp means delivery probability decreased relative to the policy's healthy control.
- Positive penalty_saved_pp means the comparison policy lost fewer delivery points than the reference.
- Positive replacement_minus_direction_delay means random replacement caused more capped delay.
- Negative fault delay means faster capped delivery on this matched bank.
- At-risk delay includes only scenes not yet delivered in the healthy control when the fault starts.
- Intervals use the five layout-seed contrasts when available; the pilot provides no interval.
- These are conditional estimates for fixed checkpoints. They do not measure training-seed uncertainty or establish teacher-to-student transfer.
- Random replacement provides a mechanism-level bridge to Lei's study; the experiments have different checkpoints and layout banks.
