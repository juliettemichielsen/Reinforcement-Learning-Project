"""Evaluate completed position-study checkpoints on the fixed paired scene bank."""
import csv
import os
import tempfile
from pathlib import Path

import torch

from evaluate_critic_study import evaluate, load_actor
from position_teacher import BURST_LENGTH, CONTACT_HINT, crate_side
from run_position_study import ARMS, EPISODES, EVAL_SEEDS, ITERATIONS, OUTPUT, SEEDS

MODES = ("frozen", "random", "adversarial")
FIELDS = ("training_seed", "arm", "side_hidden", "layout_seed", "scene", "mode", "onset",
          "victim", "side_at_onset", "delivered", "steps_capped")
HORIZON = 300


def evaluate_checkpoint(run, arm, seed, output, *, expected_iterations=ITERATIONS,
                        checkpoint_name="policy.pt", hide_physical=False, layout_seeds=EVAL_SEEDS):
    actor, config = load_actor(run, "cpu", checkpoint_name=checkpoint_name)
    if (config.seed, config.fault_hint, config.n_iters) != (seed, arm, expected_iterations):
        raise ValueError(f"Checkpoint does not match the locked protocol: {run}")
    conditions = [("clean", 0)] + [(m, t) for m in MODES for t in (0, BURST_LENGTH)]
    if hide_physical:
        if arm != CONTACT_HINT:
            raise ValueError("Physical inputs only exist on the contact-informed actor")
        conditions = [("adversarial", 0)]
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for layout_seed in layout_seeds:
            for mode, onset in conditions:
                # Side ablation is a within-checkpoint test of the primary endpoint.
                masks = [False, True] if (arm, mode, onset) == ("type_side", "adversarial", 0) else [False]
                for hidden in masks:
                    sides = []

                    def record_side(step, env, victims):
                        if step == onset and mode != "clean":
                            side = crate_side(env.scenario)[torch.arange(EPISODES), victims]
                            sides.extend(side.int().tolist())

                    victims, times = evaluate(actor, config, EPISODES, layout_seed, mode, onset,
                                              HORIZON, "cpu", fault_steps=BURST_LENGTH,
                                              hide_side=hidden, before_action=record_side, hide_physical=hide_physical)
                    for scene, (victim, time) in enumerate(zip(victims, times, strict=True)):
                        side = sides[scene] if sides and time > onset else ""
                        writer.writerow(dict(training_seed=seed, arm=arm, side_hidden=int(hidden),
                                             layout_seed=layout_seed, scene=scene, mode=mode, onset=onset,
                                             victim=victim if mode != "clean" else "", side_at_onset=side,
                                             delivered=int(time <= HORIZON), steps_capped=min(time, HORIZON)))


def publish_evaluation(arm, seed):
    run = OUTPUT / f"{arm}_s{seed}"
    out = run / "scenes.csv"
    if out.is_file():
        return
    if not run.is_dir():
        raise FileNotFoundError(f"Missing completed training run: {run.name}")
    with tempfile.TemporaryDirectory(dir=run) as temporary:
        staged = Path(temporary) / "scenes.csv"
        evaluate_checkpoint(run, arm, seed, staged)
        os.link(staged, out)
    print(f"Evaluated {run.name}", flush=True)


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    for seed in SEEDS:
        for arm in ARMS:
            publish_evaluation(arm, seed)


if __name__ == "__main__":
    main()
