# Equal-budget comparison on Juliette’s transport benchmark

[24M follow-up](../extension/README.md) · [Protocol](PROTOCOL.md) · [Results and interpretation](../../docs/matched-results.md) · [Earlier 8M study](../../docs/benchmark-results.md)

## Run a trained controller

The [result tables](../../results/matched/tables) and [75 matched checkpoints](../../docs/checkpoints.md) cover both layouts at 16M steps. From the repository root with the [CPU dependencies](../extension/README.md#set-up-the-cpu-environment), run the GRU and contact residual PPO on the same 100 starts. This example uses one development mission with an opposing robot from the start. For the full comparison, see the [test results](../../docs/matched-results.md).

```bash
python - <<'PY'
from experiments.longrun import score
from experiments.longrun.recovery import OPP
from experiments.matched.run import load

score.init()
row = next(r for r in score.panel("doorway") if r["faults"] == OPP)
for arm in ("gru", "res_contact"):
    model = load("doorway", arm, 0, 64)
    result = score.episode(row, arm, 0, 64, 100, loaded=model)
    print(arm, result["delivered"], "deliveries out of", result["episodes"])
PY
```

## Reproduce the study

Use a separate checkout for training because the queue writes to the same checkpoint paths. The branch omits intermediate weights, raw scores and logs. The training queue uses a Linux process pool. Give each worker one CPU thread. Rerunning the queue within the same study resumes saved work.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest experiments.matched.test_matched experiments.matched.test_pipeline \
    experiments.handoff.test_handoff experiments.longrun.test_longrun
python -m experiments.matched.geometry
python -m experiments.matched.search --workers 32
python -m experiments.matched.run --workers 32
python -m experiments.matched.probes --workers 16

# Regenerate the fixed controls if their raw scores are missing.
python -m experiments.handoff.evaluate --arms script teacher --workers 12
python -m experiments.handoff.evaluate --env doorway --arms route track near --workers 12
python - <<'PY'
from experiments.longrun import score

score.init()
for job in score.plan():
    if job[2] == "strong" and not job[0].exists():
        score.shard(job)
PY

python -m experiments.matched.report
python -m experiments.matched.figure
```

The report reads the fixed controls from `results/handoff/scores` and `results/longrun/scores/doorway/strong`. The figure command requires Matplotlib. Data live under `results/matched`. The report validates mission IDs, starts, checkpoint metadata, finite parameters, budgets, delivery, crossing times, victims and trigger times. It recomputes the selected trial from the development records. The original 8M code defaults to its earlier planner and reward. Running this study uses the corrected planner throughout.

| File or directory | Contents |
| --- | --- |
| tune/v*/…/done.json and chosen | Development predictions and the per-method decision |
| train/…/progress.jsonl | Mission IDs, actual reset seeds, update counts, live steps and elapsed times |
| train/…/c48.pt and c64.pt | Scored weights with actor rate multiplier, method, seed and scheduled steps |
| dev, scores | Eight-row snapshots and full mission-level JSON records |
| tables/search.csv and updates.csv | Each candidate, each seed, accepted optimizer steps and data exposure |
| tables/curves.csv and stability.csv | Unsmoothed development delivery per seed and paired late-window drift |
| tables/seeds.csv and summary.csv | Split, scenario and fault results, including failures before and after entry |
| tables/change.csv and contrasts.csv | 16M minus 12M and pairwise differences in points |
| tables/paths.csv and planner.csv | Clearance audit and test outcomes stratified by the original start |
| tables/probes.csv | Action and controller checks on the eight-row development panel |

## Which methods are comparable

Each setting and method gets three learning rates, two search seeds and five evaluation seeds. All share the same task and train mission stream. Each teacher-only control copies the corresponding DAgger rate without a search. The contact residual and contact DAgger ablations change the nominal controller of residual PPO or the teacher of DAgger to our own frozen contact controller.

* **Plain MAPPO** uses the earlier four-epoch pre-tanh implementation. Saving the sampled Normal action avoids an inaccurate inverse tanh near actuator limits. A centralized critic and shared local actor start from the benchmark configuration. The actor uses the frozen pusher weights as initialization, then adapts all layers. Only the actor rate varies. The critic rate stays at 0.0001.
* **MAPush adaptation** follows the [centralized high-level design](https://arxiv.org/pdf/2411.07104) and [released wrapper](https://github.com/collaborative-mapush/MAPush/blob/main/mqe/envs/wrappers/go1_push_upper_wrapper.py). An RRT runs once per reset, and a PPO policy chooses one shared crate subgoal every step. The controller sees global poses and obstacle geometry. The shared frozen pusher handles local execution. The corridor check uses the crate footprint and the whole candidate segment. The fallback is a centerline path. The subgoal can move ±0.25 per coordinate from a lookahead point. The released implementation uses arena-wide targets. VMAS has no quadruped gait policy, robot fall or box tilt. We keep benchmark progress and delivery rewards, then add centered inverse-distance terms for remaining goal distance and deviation from the reference and a penalty for proximity to the nearest post. They use weights 0.3, 0.5 and −0.1, divided by the horizon. Centering avoids giving a positive living reward to a team that could finish immediately. These are explicit task adaptations.
* **Residual PPO** implements the additive control rule in [Johannink et al.](https://arxiv.org/pdf/1812.03201), with PPO in place of their off-policy TD3 variant. The actor outputs a local correction bounded by 0.5 per axis. Transform back to world coordinates, add it to the fixed prior and clamp the sum to the actuator limits. The latent Normal score is used during PPO. The frozen prior, actuator transformation and externally replaced pushes are outside the trainable policy. The contact variant keeps this update and substitutes the GRU’s nominal controller.
* The **16M GRU** selects a clipped 1.6× near-crate gain for the doorway. Fault indicators supervise a training-only auxiliary loss. On the corner, `ours` is the learned subgoal and handoff policy with five supervised batches followed by PPO. These are separate policies.
* **DAgger** follows [Ross et al.](https://arxiv.org/pdf/1011.0686). The first five batches use the teacher. The student then drives and the teacher labels visited states on alternate steps. We keep at most 12,000 samples per batch and optimize on the cumulative set. The student gets local observations. The original doorway teacher has access to true crossing and a scripted approach. The contact teacher uses local observations and a latched transition. The corner teacher redirects the frozen policy. A separate cloning control for each teacher uses the same optimizer, sample cap, label rule and number of updates while always rolling out the expert.

## Reading the diagnostics

Entry is the first doorway center-line crossing or the first time the crate center reaches the exit column. A nonzero finish time counts as delivery even if entry was never recorded. The two failure columns use **all episodes** as their denominator. Summing them with delivery gives 100%. Planner strata describe starting difficulty and do not identify causal effects of RRT. The obstacle audit checks the 25 reference points against actual posts. It cannot guarantee feasible team contact or that a learned offset stays safe.

The development probe evaluates a zero-offset MAPush controller, the frozen residual prior and both teachers. `unreachable_far` and `unreachable_near` measure the share of live, non-overridden pre-entry robot decisions for which the routed prior would need a correction larger than 0.5 on at least one axis to match the contact rule. Use the `prior` row for the unmodified prior's own state distribution. Other action sequences may still work. The corner reference equals its prior. `clip_pct` measures how often the learned sum saturates on at least one component. Student action errors are measured against the corresponding teacher on the student's own trajectories, so they depend on visited states.
