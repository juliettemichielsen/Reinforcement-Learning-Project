# Combined stage-noise analysis

Pilot: 1,000 cases (20 scenes per condition). Full: 30,000 cases (600 scenes per condition across five fresh layout seeds). Both use the same verified checkpoints.

## Persistent ±90° misalignment versus independent jitter

Positive effects indicate additional impairment. This table uses common eligible scenes.

| Policy | Stage | Pilot n | Pilot delay | Full n | Full delay | Full 95% interval |
|---|---|---:|---:|---:|---:|---|
| baseline | approach | 3 | 0.00 | 72 | -0.64 | [-2.01, 0.73] |
| baseline | contact | 3 | -4.67 | 72 | -0.13 | [-7.05, 6.78] |
| baseline | transport50 | 3 | 2.33 | 72 | 3.58 | [-10.44, 17.61] |
| baseline | goal80 | 3 | 2.00 | 72 | -0.26 | [-0.83, 0.31] |
| type_side_s201 | approach | 3 | 0.00 | 74 | 0.20 | [-1.06, 1.46] |
| type_side_s201 | contact | 3 | 2.33 | 74 | 0.08 | [-4.59, 4.75] |
| type_side_s201 | transport50 | 3 | 13.00 | 74 | 4.52 | [-1.23, 10.27] |
| type_side_s201 | goal80 | 3 | 0.67 | 74 | 0.46 | [-0.46, 1.38] |

## Additional persistence contrast: ±90°, hold 15 versus hold 1

Exploratory comparison motivated by the pilot.

| Policy | Stage | Pilot n | Pilot delay | Full n | Full delay | Full 95% interval |
|---|---|---:|---:|---:|---:|---|
| baseline | approach | 3 | 0.00 | 72 | -0.34 | [-2.35, 1.67] |
| baseline | contact | 3 | 20.33 | 72 | -0.26 | [-3.22, 2.71] |
| baseline | transport50 | 3 | 37.00 | 72 | 2.92 | [-3.75, 9.58] |
| baseline | goal80 | 3 | 2.00 | 72 | -0.21 | [-0.65, 0.22] |
| type_side_s201 | approach | 3 | 0.00 | 74 | -0.04 | [-0.29, 0.22] |
| type_side_s201 | contact | 3 | 5.33 | 74 | -0.86 | [-2.98, 1.27] |
| type_side_s201 | transport50 | 3 | 30.00 | 74 | -1.53 | [-6.73, 3.66] |
| type_side_s201 | goal80 | 3 | 0.67 | 74 | 0.65 | [-0.37, 1.67] |

![Persistence replication](persistence_replication.png)

![Milestone eligibility](eligibility_replication.png)

## Juliette's doorway experiment: geometry and directional precision

| Door width | Straight-line reward (%) | Path reward (%) | Gain (pp) |
|---|---:|---:|---:|
| 0.90 | 63.75 | 70.50 | 6.75 |
| 0.60 | 42.75 | 53.50 | 10.75 |
| 0.45 | 32.25 | 38.25 | 6.00 |

![Healthy doorway reference](juliette_doorway_reference.png)

Source: [Juliette's doorway branch](https://github.com/juliettemichielsen/Reinforcement-Learning-Project/tree/juliette/doorway).

Her healthy-team results motivate testing angular persistence around doorway crossing. The stage-noise trials are open-floor results, so this reference does not establish a joint doorway-noise effect.

## Interpretation and reproducibility

- Pilot and full results are shown separately; the pilot is not pooled into the full estimate.
- Full intervals describe five nonempty layout-seed means for fixed checkpoints, not training-seed variation.
- Common eligible scenes must reach all four physical milestones in time. This selects a subset of initial scenes.
- Stage, persistence and policy comparisons are provided in the replication CSVs. The full-minus-pilot value is descriptive, not a paired statistical contrast between independent banks.
- [Pilot report](../stage_1000_episodes/analysis/COMPARISON.md)
- [Full report](../stage_30000_episodes/analysis/COMPARISON.md)
