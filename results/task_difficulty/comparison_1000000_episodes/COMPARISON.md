# Fault comparison (1,000,000 episodes per experiment)

One opposing drive for 150 actions versus partial actuator degradation for 150 actions.

## Severe actuator degradation (25% effectiveness)

| Policy | Mass | Healthy | Opposing | Partial | Opposing delay | Partial delay |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 10 | 67.85% | 35.52% | 59.77% | 141.83 | 28.64 |
| baseline | 15 | 49.13% | 24.93% | 41.28% | 113.32 | 30.14 |
| baseline | 20 | 35.88% | 18.48% | 29.10% | 98.57 | 30.72 |
| baseline | 25 | 27.52% | 14.09% | 22.01% | 88.77 | 30.88 |
| baseline | 30 | 21.74% | 11.27% | 17.14% | 80.20 | 29.54 |
| type_side_s201 | 10 | 69.76% | 37.86% | 63.06% | 137.99 | 24.04 |
| type_side_s201 | 15 | 50.68% | 26.64% | 43.84% | 111.79 | 27.15 |
| type_side_s201 | 20 | 37.45% | 19.46% | 31.07% | 98.45 | 28.79 |
| type_side_s201 | 25 | 28.72% | 14.80% | 23.58% | 88.91 | 29.01 |
| type_side_s201 | 30 | 22.69% | 11.89% | 18.22% | 80.76 | 28.16 |

![Success and fault delay](fault_comparison.png)

The mechanisms have matched durations, not necessarily matched severity.

Results describe the tested checkpoints and do not establish teacher-to-student transfer or formal guarantees.
