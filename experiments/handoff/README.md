# Reproducing the handoff study

Run from the repository root. See [decisions and endpoints](PROTOCOL.md) and [the extended comparison](../../docs/benchmark-results.md). This is a research comparison on two slices of Juliette's manifest. Keep the supplied manifest, scenario code and `runs/baseline/policy.pt` together. The frozen pusher is shared by the methods that use it and is stored separately from the heads. CPU evaluation on the GCP instance used Python 3.12.3, torch 2.15.0+cpu, vmas 1.5.2, torchrl 0.15.0, tensordict 0.15.6 and numpy 2.5.5. The branch includes only the extended comparison tables. The commands below for the earlier study require its raw archive or a fresh training run.

## Analyze a full handoff archive

```bash
py=python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m experiments.handoff.verify   # check the supplied archive only
"$py" -m experiments.handoff.report
"$py" -m experiments.handoff.timing
"$py" -m experiments.handoff.audit_planner
"$py" -m experiments.handoff.dashboard
"$py" -m experiments.handoff.diagnose --details
```

The first command checks every expected mission ID, seed, model digest, scheduled step budget, start hash, deadline, trigger and healthy twin. It fails if any team is missing. `--partial` writes a separate interim view for complete seeds. The full tables are under `results/handoff/tables/`.

| File | Contents |
|---|---|
| `comparison.html` | Self-contained interactive view, including seed differences and stages |
| `summary.csv` | Per-method means for both splits, geometries, noise and fault schedules |
| `seeds.csv` | Same metrics before averaging over training seeds |
| `deltas.csv` | Study arm minus reference, in percentage points, with descriptive paired intervals |
| `pairs.csv` | Episodes won and lost on the same starts against each comparator |
| `missions.csv` | One line per scored row and policy with counts and digests. Delivery and entry are counts out of 100 here |
| `timing.csv` | Entry time, late failures and deliveries before entry in the doorway |
| `planner.csv` | Delivery and entry for direct paths, RRT paths and fallback paths |
| `archive_check.csv` | New minus archived delivery count for every overlapping plain row |

The JSON files under `scores/<setting>/<arm>/s<seed>/` retain per-episode outcomes. A positive finish or entry time is one-based. Zero means unseen by the deadline or first delivery. The schedule uses zero-based trigger indices. A trigger of −1 means no qualifying start. Ignore the victim field when its trigger is −1. The simulator allocates one empty trigger column on healthy missions. Numeric seed −1 denotes a fixed comparator. For fixed methods the model digest identifies the baseline dependency, not the hand-coded rule. The scripted controller does not use learned weights.

## Run one robot

```python
from experiments.handoff.deploy import LocalPolicy

robot = LocalPolicy("doorway", "contact", seed=0)
robot.reset()                     # start of a mission
# action = robot(observation)     # at every simulator step
```

Give each robot its own policy instance and call it once per step. The input contains robot position and velocity, crate minus goal, crate minus robot, crate velocity, goal-overlap indicator, and doorway or corner center minus robot, in that order. There are 13 noisy scalars. Outputs are the two bounded command components before simulator scaling. For corners use `LocalPolicy("corner", "route")` for the fixed reference or `LocalPolicy("corner", "adaptive", seed=0)` for the trained controller. The fixed contact controller is `LocalPolicy("doorway", "near")`. `check_deploy` replays the same noisy inputs individually and in batches. Tiny CPU matrix-multiplication roundoff can accumulate along separate trajectories.

## Recreate the experiments

Use a clean copy for retraining. The launcher resumes from existing checkpoints and the evaluator resumes existing rows if the model digest and batch size agree. A new experiment that changes runner or controller code needs a fresh output directory. Use one batch of 100 per evaluation row, since changing the batch size also changes the generated layouts. Set `py` to the active Python interpreter. The following is the serial order of dependencies. Independent phases ran concurrently on the 32-vCPU GCP host.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/handoff/logs
for task in doorway_r8 corner_r4; do
  for seed in 0 1 2 3 4; do
    run=k_${task}_plain_s$seed
    if [ ! -s runs/$run/policy.pt ]; then
      "$py" -m experiments.database.train --env "${task%_r*}" --robots "${task#*_r}" \
        --seed "$seed" --n_iters 200 --target_kl 0.02 --run_name "$run"
    fi
  done
done
"$py" -m experiments.handoff.train_all --arms bc dagger --workers 10
"$py" -m experiments.handoff.train_all --arms ours mapush residual --workers 11
"$py" -m experiments.handoff.train_all --arms adaptive --workers 10
"$py" -m experiments.handoff.train_all --env doorway --arms contact distill --workers 5
"$py" -m experiments.handoff.evaluate --arms plain script teacher bc dagger ours adaptive mapush residual --workers 24
"$py" -m experiments.handoff.evaluate --env doorway --arms route track near contact distill --workers 16
"$py" -m experiments.handoff.audit_planner --record
```

The final two scoring commands cover every selected test and held-out mission. They exclude separately flagged rows in the unmodified manifest. The original three plain checkpoints were reused, seeds 3 and 4 were trained with the same command. The original benchmark uses its own environment sampler and optimizer. The other full runs share scheduled interaction budgets, training rows and seeds, with five expert batches charged to learners that use them. Their logs report the number of live transitions for each PPO rollout. Early successes can reduce that number. The underlying open-floor training is sunk cost. The new training schedules are deterministic via `demos.schedule`.

## Development and verification

```bash
"$py" -m experiments.handoff.evaluate --arms bc ours dagger mapush residual teacher route script \
  --seeds 0 1 --screen --split dev --out screen --workers 6
"$py" -m experiments.handoff.approach
"$py" -m experiments.handoff.thresholds
"$py" -m experiments.handoff.ablate --workers 7
"$py" -m experiments.handoff.finish_probe
"$py" -m experiments.handoff.pace_probe
"$py" -m experiments.handoff.ablate --contact --workers 4
"$py" -m experiments.handoff.check_deploy
"$py" -m experiments.handoff.test_batch
"$py" -m unittest experiments.handoff.test_handoff tests.test_database tests.test_corner
```

Development files under `results/handoff/` include `approach_dev.csv`, `thresholds_dev.csv`, `finish_dev.csv` and `pace_dev.csv` from the Mac. The final benchmarks, screens and `ablation_dev.csv` and `contact_dev.csv` are from GCP. The locally derived planner masks were independently reproduced on GCP. The contact probe's `split` mode is the fixed near-contact rule. The paired component removals keep the trained weights, vary the switch or correction, and run from fresh resets on dev only. The imitation rows use the corresponding checkpoint before PPO.

This code adds an independent evaluation runner specialized for the two unrotated VMAS scenarios, with the original reset, schedule and force kernels. `test_batch` compares every simulated step to the original VMAS environment, including noise, positions, trigger times, affected robot and first goal contact. Revalidate if the simulator, physical parameters or scenarios change.
