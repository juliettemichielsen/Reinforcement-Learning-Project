# Do the teacher’s explicit fault hints improve the local student’s response?

Both local students learn from the same frozen teachers. During labeling one teacher input carries the true active fault type and side; the control replaces all four values with zeros. Both training pipelines keep the same actual fault schedule and loss weighting. The five pairs each received 600,000 new transitions from the same nominal initialization. All students act on their own local observations and receive no hints during testing.

## Does the real-hint student lose fewer deliveries?

| Fault start | Teacher hints | Healthy delivery | Faulted delivery | Net penalty (points) |
|---:|---|---:|---:|---:|
| 0 | real | 81.05% | 65.75% | 15.30 |
| 0 | masked | 80.55% | 66.60% | 13.95 |
| 75 | real | 78.10% | 76.00% | 2.10 |
| 75 | masked | 78.50% | 76.40% | 2.10 |

A positive penalty saved means the real-hint student lost fewer deliveries when the fault was switched on. Each healthy/fault pair started from identical simulator state with the same selected robot. Action 0 is primary. For action 75 a common nominal policy controlled the team up to the switch; each student took control in both branches at that point.

| Start | Penalty saved, pp (95% CI) | Faulted delivery gain, pp (95% CI) | Healthy delivery gain, pp (95% CI) | Crate progress saved, simulator units (95% CI) |
|---:|---:|---:|---:|---:|
| 0 | -1.35 (-3.52 to +0.82) | -0.85 (-2.35 to +0.65) | +0.50 (-1.97 to +2.97) | -0.0000 (-0.0010 to +0.0009) |
| 75 | +0.00 (-1.73 to +1.73) | -0.40 (-1.76 to +0.96) | -0.40 (-1.83 to +1.03) | -0.0000 (-0.0011 to +0.0010) |

Across the 2,000 paired early-fault episodes per arm (the same 400 layouts reused across five seeds), lost means that a healthy delivery became a failure; rescued means the reverse. The delivery penalty above uses losses minus rescues.

| Teacher hints | Healthy deliveries lost | Healthy failures rescued |
|---|---:|---:|
| real | 319 | 13 |
| masked | 302 | 23 |

## Do the three healthy robots change their pushes?

A fixed nominal controller generated pairs of healthy and faulted observations. Both local students saw exactly the same pairs. We measured how much each robot’s commanded force vector changed, on the first 20 decisions after contact and before the burst ended, while both branches were still unfinished. These diagnostic commands did not drive the delivery rollouts.

| Start | Real-hint command change | Masked-hint command change | Real minus masked (95% CI) | Difference along the clean goal axis (95% CI) |
|---:|---:|---:|---:|---:|
| 0 | 0.1399 | 0.1397 | +0.0002 (-0.0031 to +0.0035) | +0.0001 (-0.0017 to +0.0019) |
| 75 | 0.1322 | 0.1319 | +0.0003 (-0.0017 to +0.0023) | +0.0001 (-0.0005 to +0.0007) |

## Interpretation

The paired primary interval includes zero. This comparison does not establish that real hints reduce the delivery penalty.
The paired response-magnitude contrast does not resolve a difference between the students.
Changing force under different local observations demonstrates feedback to the physical disturbance. It does not by itself show that a robot identified the failed teammate. The masked teacher still retains its training and sees the physical scene.

Intervals describe variation over five matched training seeds, conditional on the same 400 new layouts per onset. The paper claim about delivery uses the early fault. Burst progress and the late switch are secondary.

[Per-seed delivery, net losses, rescues and pushes](by_seed_and_arm.csv) · [Paired contrasts](paired_differences.csv) · [Intervals](intervals.csv)
