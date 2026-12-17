# Long training and local fault recovery

[Study report](../../docs/benchmark-results.md) · [Decisions fixed before scoring](PROTOCOL.md) · [Learning curves](../../results/longrun/tables/learning.html)

Run commands from the repository root. Keep the supplied manifest, frozen pusher at `runs/baseline/policy.pt`, and the [earlier study](../handoff/README.md) together. The GCP host used Python 3.12, PyTorch 2.15 CPU, VMAS 1.5.2, TorchRL 0.15.0, TensorDict 0.15.6 and NumPy. These CPU-specific kernels assume the two unrotated transport scenarios. Parity tests depend on these library versions.

## Inspect the published tables

The branch includes the analysis code, aggregate tables, individual seed scores, and development curves. It omits the large raw score files, logs, and model checkpoints. Open `results/longrun/tables/learning.html` locally or run these commands from an environment with the repository dependencies installed.

```bash
python -m unittest experiments.longrun.test_longrun experiments.handoff.test_handoff
python -m experiments.longrun.dashboard
python -m experiments.longrun.figure
```

To train one small example, run `python -m experiments.longrun.recovery doorway gru 0 --smoke`. Omit `--smoke` to train the full GRU and save the model needed for the single-robot example.

## Rebuild the analysis with the full archive

```bash
py=python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ -d results/longrun/sha ]; then
  for manifest in results/longrun/sha/*.txt; do shasum -a 256 -c "$manifest" >/dev/null || exit 1; done
fi
"$py" -m unittest experiments.longrun.test_longrun
"$py" -m experiments.longrun.report
"$py" -m experiments.longrun.dashboard
"$py" -m experiments.longrun.figure  # optional overview with matplotlib
```

The report checks the expected training seeds, every snapshot and its step count, the exact development panel, endpoint mission IDs, batch sizes, initial-state fingerprints, model digests, delivery and crossing counts, deadlines, triggers, fault victims and healthy twins. Comparisons with frozen rules use raw files from `results/handoff/scores`. Earlier models are used to check the 2M training prefixes. The prefix audit runs when corresponding 2M checkpoints exist. The original archive also has resume states with optimizer and teacher data.

| Output under results/longrun | Interpretation |
|---|---|
| train/&lt;setting&gt;/&lt;arm&gt;/s&lt;seed&gt;/c01.pt … c32.pt | Network weights, environment, seed, method, scheduled steps and snapshot index |
| dev | 8 development rows per checkpoint, 32 starts per row, one JSON record per line |
| scores | Final batches in shards of 16 rows, each with 100 episode-level outcomes and start hash |
| logs | Training logs, objective checks and benchmark timings |
| reference | Short stock-trainer configurations and logs |
| saturation.csv | Initial divergence on ten paired, unchanged policies |
| tables/curves.csv and stability.csv | Individual learning curves and late-window paired differences |
| tables/prefix.csv | Weight comparison against every applicable earlier full-budget head |
| tables/cli_time.csv, equal_work.csv, timing.csv, speed.csv and updates.csv | Throughput, skipped rounds, optimizer work and measured costs |
| tables/missions.csv, seeds.csv and summary.csv | Delivery and failure stages per mission, per seed and as seed means |
| tables/contrasts.csv | Study arm minus comparator in percentage points and descriptive seed intervals |
| tables/detection.csv | Local discrimination and gate use on paired healthy and opposing starts |

Zero finish or crossing means the event was unseen by the deadline or first success. Positive times are one-based. Trigger indices are zero-based, with −1 for an unobserved event. Ignore the victim ID when the trigger is −1. Scores include all scheduled missions, even when an event never occurred. The secondary cost metric includes only episodes where all scheduled events triggered and compares those to their healthy twins. Undefined costs stay blank. See [the benchmark analysis](../handoff/report.py).

## Run a trained checkpoint locally

```python
from experiments.longrun.deploy import Robot
agent = Robot("doorway", "gru", seed=0, index=32)
agent.reset()
# Call once on every step, independently for each robot.
# command = agent(noisy_observation)
```

Use a fresh instance per robot, reset at mission start, and pass exactly the 13 noisy inputs in the [original order](../handoff/README.md). The interface never takes labels, victim IDs, teammate state or global geometry. It excludes the centralized MAPush adaptation. For the fixed high-gain controller choose `strong`. For fast four-epoch MAPPO with pre-tanh ratios choose `plain_z`.

## Training from scratch

Use a separate clean copy for a new experiment. The following commands regenerate the fixed controls as well as the trained teams. To audit exact 2M prefixes, also reproduce the earlier handoff models. Set `py` to the Python executable. The following order works on one machine. On the 32-vCPU GCP host independent training queues and the scorer overlapped. A single learner or evaluator uses one CPU thread. Retries of the same experiment resume from the latest optimizer snapshot on that machine. Never run two writers for the same team. Scoring skips existing shards, so use a new output directory after changing methods, seeds or environment code.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=results/longrun
mkdir -p "$dir/logs"
"$py" -m experiments.handoff.evaluate --arms script teacher --workers 12
"$py" -m experiments.handoff.evaluate --env doorway --arms route track near --workers 12
"$py" -m experiments.longrun.parity > "$dir/logs/plain.log"
"$py" -m experiments.longrun.saturation
for name in doorway corner; do
  k=8
  if [ "$name" = corner ]; then k=4; fi
  "$py" -m experiments.database.train --env "$name" --robots "$k" --seed 0 --target_kl 0.02 --n_iters 6 --run_name "ref_$name" > "$dir/logs/ref_$name.log"
  mkdir -p "$dir/reference/$name"
  cp runs/ref_"$name"/{config.json,log.csv,missions.csv} "$dir/reference/$name/"
  "$py" -m experiments.longrun.bench "$name" 4 > "$dir/logs/bench_$name.log"
  batches=180
  if [ "$name" = corner ]; then batches=200; fi
  "$py" -m experiments.longrun.bench "$name" 6 "$batches" > "$dir/logs/equal_$name.log"
done
"$py" -m experiments.longrun.queue --arms plain plain4 plain_z --workers 20
"$py" -m experiments.longrun.queue --workers 17
"$py" -m experiments.longrun.queue --arms bc --workers 2
"$py" -m experiments.longrun.queue --arms gru memoryless --env doorway --workers 3
"$py" -m experiments.longrun.score --workers 32
"$py" -m experiments.longrun.report
"$py" -m experiments.longrun.dashboard
"$py" -m experiments.longrun.figure  # optional overview with matplotlib
```

For a small check, use `"$py" -m experiments.longrun.plain doorway plain_z 0 --smoke`, `"$py" -m experiments.longrun.train corner dagger 0 --smoke` or `"$py" -m experiments.longrun.recovery doorway gru 0 --smoke`. These runs skip writing production snapshots. The optional development-only fixed gain sweep is `"$py" -m experiments.longrun.probe`. It used six unmirrored healthy rows and their six immediate-opposition twins.

## What changes between arms

* `plain` keeps the 20-epoch cap, 0.02 KL target and 1.5× stop factor. The vectorized CPU rollout uses the stock simulator's reset, noise and event rules and preserves its reward, GAE and faulty-agent mask. Optimizer batches are dense tensors. This is an independent implementation with a different random draw and minibatch order. `plain4` lowers the cap to four. `plain_z` also retains the normal draw before tanh so the Jacobian cancels in the probability ratio. Actions and entropy sampling still use the bounded distribution. A six-round `plain8` log is a diagnostic only.
* `mapush`, `residual`, `dagger`, `ours`, `adaptive`, `contact` and `distill` extend the earlier training code. These are adapted mechanisms on this simulator. See [prior method definitions](../handoff/PROTOCOL.md). The three learned handoff variants use five batches of demonstrations and 195 PPO batches. The two DAgger variants query the teacher on student states after five batches. `clone` is an expert-only direct student. `bc` extends the original hierarchical cloning model to the entire budget. For hierarchical PPO, the first 1,000 imitation updates are counted separately. Its additional imitation regularizer shares PPO steps.
* `gru` and `memoryless` start with the frozen local contact controller. Their training sampler deliberately includes more immediate opposing failures. Every five-batch block pairs healthy and opposing starts and includes a second opposing batch. A detector is trained with simulator labels on live, non-overridden robots. The actor learns whether to multiply the nominal command by 1.6 near the crate, subject to componentwise clipping. There is no learned change to direction or to the contact geometry. The GRU receives its own previous command. The feedforward model receives zeros in its place. `reset` evaluates the GRU without either hidden history or the previous action. `strong` applies the fixed gain at every eligible step.
* Six paired timing repetitions alternate execution order under the same server load. Compare a rollout plus fixed numbers of optimizer steps at each cap, with the same optimizer inputs for each implementation. This ignores the KL guard for timing only. The training logs measure actual guarded work with different concurrent CPU loads. The earlier four-trial check measures collection and 12 minibatches separately. No speed estimate is a GPU result.
