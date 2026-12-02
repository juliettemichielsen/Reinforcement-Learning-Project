# Does a teacher need to experience failures?

Each final policy ran on the same 400 new layouts. Delivery means the crate reached its goal within 300 actions. Students had only local observations. Both teachers gave action targets with their fault hints off.

## Student delivery

| Test | Healthy-trained teacher | Fault-trained teacher | Difference in points (95% interval) |
|---|---:|---:|---:|
| All four robots healthy | 77.70% | 78.70% | +1.00 (-1.39 to +3.39) |
| One affected, 75 actions | 64.15% | 65.55% | +1.40 (-2.95 to +5.75) |
| One affected, 150 actions | 43.25% | 46.20% | +2.95 (-0.42 to +6.32) |
| Two affected, 75 actions | 49.25% | 50.80% | +1.55 (-0.72 to +3.82) |
| Average of the two unseen schedules | 46.25% | 48.50% | +2.25 (-0.42 to +4.92) |

Switching from healthy teams to the two unseen schedules cost 31.45 delivery points in the healthy-trained arm and 30.20 in the fault-trained arm. The estimated reduction in this drop was +1.25 points (95% interval -0.41 to +2.91).

## Teacher delivery

| Test | Healthy-trained teacher | Fault-trained teacher | Difference in points (95% interval) |
|---|---:|---:|---:|
| All four robots healthy | 79.10% | 79.55% | +0.45 (-2.38 to +3.28) |
| One affected, 75 actions | 65.20% | 66.65% | +1.45 (-2.30 to +5.20) |
| One affected, 150 actions | 44.60% | 46.15% | +1.55 (-1.63 to +4.73) |
| Two affected, 75 actions | 49.35% | 51.50% | +2.15 (-0.20 to +4.50) |
| Average of the two unseen schedules | 46.98% | 48.83% | +1.85 (-0.86 to +4.56) |

Switching from healthy teams to the two unseen schedules cost 32.12 delivery points in the healthy-trained arm and 30.73 in the fault-trained arm. The estimated reduction in this drop was +1.40 points (95% interval +0.73 to +2.07).

## Scope

The primary comparison is the student's reduction in delivery drop. Each interval uses five paired training seeds on this fixed layout bank. Both students practiced with failures. Both teachers saw the same healthy pushing demonstrations. Only the fault-trained teacher experienced failures and their accompanying information during PPO. The holdout changes the number or duration of opposing drives in this simulator.
