# Model-random comparison (102,000 rollouts)

Matched evaluation: 5 layout seed(s), 200 scenes per seed, delivery deadline 300, time cap 900.

## Early ±90° directional noise versus random replacement

| Policy | Mass | Healthy (%) | Direction (%) | Replacement (%) | Direction delay | Replacement delay |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 66.40 | 64.10 | 62.30 | 11.13 | 16.99 |
| baseline | 20 | 35.60 | 34.00 | 30.60 | 8.98 | 23.48 |
| baseline | 30 | 22.10 | 21.60 | 18.60 | 6.43 | 19.25 |
| type_side_s201 | 10 | 69.50 | 66.80 | 64.50 | 5.21 | 16.55 |
| type_side_s201 | 20 | 35.40 | 35.10 | 32.40 | 4.90 | 16.00 |
| type_side_s201 | 30 | 22.50 | 22.00 | 20.60 | 6.07 | 14.24 |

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
