# Does demonstrating the recovery maneuver help the learned teacher?

**Passed the prespecified criteria for starting the student.**

Five pairs of teachers each started from the same saved position-aware policy within the pair. Each received 600,000 additional simulator transitions after 3M transitions of shared fine-tuning. The demonstration teacher spent 120,000 collecting examples and 480,000 learning from its own rollouts. The control used the full 600,000 for ordinary reinforcement learning. Both kept the same observations and reward. Both used their learned actions throughout evaluation.

| Condition | Ordinary teacher | Demonstration teacher | Paired gain in points | 95% interval |
|---|---:|---:|---:|---:|
| Opposing push, start 0 | 56.05% | 65.10% | +9.05 | +5.74 to +12.36 |
| Healthy | 69.80% | 78.00% | +8.20 | +3.02 to +13.38 |
| Frozen, start 0 | 65.45% | 74.20% | +8.75 | +3.84 to +13.66 |
| Frozen, start 75 | 65.75% | 72.45% | +6.70 | +2.94 to +10.46 |
| Random force, start 0 | 65.20% | 74.20% | +9.00 | +5.09 to +12.91 |
| Random force, start 75 | 66.35% | 72.85% | +6.50 | +2.91 to +10.09 |
| Opposing push, start 75 | 69.65% | 78.10% | +8.45 | +4.78 to +12.12 |

## Decision

- Early opposing fault passed. Require a mean gain of at least five percentage points with a lower confidence bound above zero.
- Healthy delivery passed. Require the lower confidence bound on the difference to exceed −2 percentage points.

The delivery gain under the early fault exceeded the healthy gain by +0.85 points (descriptive paired 95% interval -2.85 to +4.55). The similar improvements support a general crate-handling benefit. This experiment leaves the need for privileged fault information open.

## Did the teacher learn the maneuver?

On identical fresh recovery states, the average squared error per push component relative to the scripted action was 0.3818 for the ordinary teacher and 0.3098 for the demonstration teacher (18.9% reduction). The script generated the states for this separate action check. Delivery above uses independent rollouts of each learned actor.

| Training pair | Healthy robot actions available for imitation | Ordinary deliveries | Demonstration deliveries | Primary difference in points |
|---:|---:|---:|---:|---:|
| 201 | 8514 | 224/400 | 260/400 | +9.00 |
| 202 | 10374 | 225/400 | 260/400 | +8.75 |
| 203 | 9582 | 225/400 | 254/400 | +7.25 |
| 204 | 8241 | 227/400 | 254/400 | +6.75 |
| 205 | 9120 | 220/400 | 274/400 | +13.50 |

Each seed used the same 400 fresh layouts. The paired 95% intervals describe variation across five training seeds for this fixed layout bank and shared nominal initialization. The comparison tests the complete choice of how to spend the sample budget, including the smaller number of PPO updates in the demonstration condition.
