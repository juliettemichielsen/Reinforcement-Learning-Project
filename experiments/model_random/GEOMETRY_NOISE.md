# Geometry-aware angular-noise fine-tuning (planned experiment)

This extension preserves the existing open-floor model-random results. It uses the team's
three four-robot database environments and the environment-specific actors from
main commit `b3f9a12`. Each control, jitter and persistent arm starts from identical
actor weights within an environment and seed; the centralized critic and optimizer
are newly initialized. These are three separately trained types of policies, not
zero-shot cross-environment transfer.

## Protocol

- Training: all native train missions for that geometry, preserving original native faults
  and Gaussian noise; matched mission and fresh layout seeds in each arm.
- Added angular fault: one uniformly selected robot, probability 0.75 for the two noise
  arms, 75 actions, uniform angular bound 45° or 90°, hold 1 or 15 actions.
- Trigger distribution: equal mixture of a uniform clock onset (0 through H−75),
  contact and each of the two geometry milestones specified below. Angle streams
  are independently seeded; native scheduled faults take priority.
- Test: held-out healthy-native mission rows (both Gaussian backgrounds), nominal
  angular control and ±90° at each milestone with holds 1, 15, 75; 75 is unseen during training.
- Metrics: delivery by native deadline (300 open/doorway; 500 corner), paired capped
  delay and success loss versus each same-policy nominal twin, actual angular exposure,
  crossing/turning rate, and paired treatment-minus-control estimates across training seeds.
  Untriggered cases stay in unconditional estimates and are not evidence of recovery.

| Environment | Test rows | Milestones |
|---|---:|---|
| open | 4 | contact, progress:0.5, progress:0.8 |
| doorway | 48 | contact, door_entry, door_straddle |
| corner | 80 | contact, turn_entry, turn_mid |

## Commands (zsh, repository root)

Nine-run development pilot:

```zsh
for env in open doorway corner; do
  for arm in control jitter persistent; do
    python -u -m experiments.model_random.geometry_noise train \
      --env "$env" --robots 4 --arm "$arm" --seed 201 \
      --init_actor "runs/db_${env}_r4/policy.pt" \
      --run_name "geo_pilot_${env}_${arm}_s201" \
      --n_iters 10 --frames_per_round 3000 || break 2
  done
done
```

Check nominal performance across dev rows before the full study. Corner training in
the inherited checkpoint was unstable; if changing the initialization or budget is
needed, decide using dev alone, then use the same initializer/budget for all three arms.

```zsh
for env in open doorway corner; do
  python -u -m experiments.model_random.geometry_noise evaluate \
    --env "$env" --split dev --nominal-only --episodes 3 \
    --who "db_${env}_r4" "geo_pilot_${env}_control_s201" \
      "geo_pilot_${env}_jitter_s201" "geo_pilot_${env}_persistent_s201" \
    --out "results/model_random/geometry_noise/dev/$env" || break
done
```

Full 45-policy matched training (100 rounds, 44.7M frames):

```zsh
for env in open doorway corner; do
  for seed in 201 202 203 204 205; do
    for arm in control jitter persistent; do
      python -u -m experiments.model_random.geometry_noise train \
        --env "$env" --robots 4 --arm "$arm" --seed "$seed" \
        --init_actor "runs/db_${env}_r4/policy.pt" \
        --run_name "geo_${env}_${arm}_s${seed}" \
        --n_iters 100 --frames_per_round 10000 || break 3
    done
  done
done
```

Full evaluation: 99,000 scheduled fine-tuned cases plus 6,600 inherited-policy reference cases.

```zsh
for env in open doorway corner; do
  models=("db_${env}_r4")
  for seed in 201 202 203 204 205; do
    for arm in control jitter persistent; do
      models+=("geo_${env}_${arm}_s${seed}")
    done
  done
  python -u -m experiments.model_random.geometry_noise evaluate \
    --env "$env" --who "${models[@]}" --split test --episodes 5 \
    --out "results/model_random/geometry_noise/test/$env" || break
done
```

Replay existing inherited policy on a dev layout (no training):

```zsh
python -m experiments.model_random.geometry_noise replay \
  --who db_doorway_r4 --id door_w0.90_y0.30_m0_r4_healthy_a0.00s0.00_s3 \
  --event door_entry --angle 90 --hold 75 --episodes 2 --scene 0 \
  --out results/model_random/geometry_noise/visualizations/doorway_reference.gif
```

To replay an evaluated policy, supply the identical benchmark batch size
(`--episodes`), row ID, angle, hold and episode index, plus `--benchmark`
pointing to the corresponding output directory. Replay checks the recorded
outcome, onset and effective exposure length. Opaque reference replay is not
evidence of improved training; select qualitative examples separately from
the statistical analysis.

## Verification in isolated checkout

Python syntax checks passed. All nine one-round, 1,500-frame training smoke tests
completed and shared mission IDs across arms. Magnitude preservation, 75-action
duration and native-fault priority verified in every simulator. A small doorway
development evaluation was reproduced by deterministic three-policy replay.
These smoke tests validate the pipeline, not a scientific robustness claim.
