# Fault comparison (40,000 episodes per experiment)

One opposing drive for 150 actions versus partial actuator degradation for 150 actions.

## Severe actuator degradation (25% effectiveness)

| Policy | Mass | Healthy | Opposing | Partial | Opposing delay | Partial delay |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 68.00% | 35.80% | 60.80% | 138.23 | 26.64 |
| baseline | 15 | 49.50% | 24.40% | 41.80% | 118.07 | 27.07 |
| baseline | 20 | 35.00% | 16.40% | 29.40% | 106.11 | 30.54 |
| baseline | 25 | 27.90% | 12.80% | 21.80% | 95.07 | 29.27 |
| baseline | 30 | 22.40% | 11.00% | 17.60% | 81.81 | 29.44 |
| type_side_s201 | 10 | 71.50% | 37.80% | 64.60% | 152.28 | 24.98 |
| type_side_s201 | 15 | 52.10% | 25.70% | 43.70% | 120.90 | 28.14 |
| type_side_s201 | 20 | 36.50% | 18.20% | 31.90% | 104.62 | 26.76 |
| type_side_s201 | 25 | 30.10% | 13.30% | 24.60% | 96.07 | 24.68 |
| type_side_s201 | 30 | 24.30% | 11.50% | 19.00% | 89.16 | 24.57 |

![Success and fault delay](fault_comparison.png)

The mechanisms have matched durations, not necessarily matched severity.

Results describe the tested checkpoints and do not establish teacher-to-student transfer or formal guarantees.
