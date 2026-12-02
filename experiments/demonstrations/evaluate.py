"""Evaluate both final actors without the scripted maneuver on the fresh layout bank."""
import argparse
import csv
import os
from pathlib import Path
import tempfile
import time

import torch

from experiments.protocol import (ARMS, CONDITIONS, EPISODES, HORIZON, LAYOUT_SEEDS, PARENTS,
                                 PRIMARY, SEEDS, STUDY, ppo_iterations, write_csv)
from transport.teacher_rollout import evaluate, load_actor
from transport.position_teacher import BURST_LENGTH, active_contact, crate_side
from transport.watch import push_policy


FIELDS = ("training_seed", "arm", "side_hidden", "layout_seed", "scene", "mode", "onset",
          "victim", "side_at_onset", "delivered", "steps_capped")


def evaluate_checkpoint(run, arm, seed, output):
    actor, config = load_actor(run, "cpu")
    if (config.seed, config.fault_hint, config.n_iters) != (seed + 10_000, "type_side", ppo_iterations(arm)):
        raise ValueError(f"Checkpoint does not match the locked protocol: {run}")
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for layout_seed in LAYOUT_SEEDS:
            for mode, onset in CONDITIONS:
                # Side ablation is a within-checkpoint test of the primary endpoint.
                masks = [False, True] if (mode, onset) == PRIMARY else [False]
                for hidden in masks:
                    sides = []

                    def record_side(step, env, victims):
                        if step == onset and mode != "clean":
                            side = crate_side(env.scenario)[torch.arange(EPISODES), victims]
                            sides.extend(side.int().tolist())

                    victims, times = evaluate(actor, config, EPISODES, layout_seed, mode, onset,
                                              HORIZON, "cpu", fault_steps=BURST_LENGTH,
                                              hide_side=hidden, before_action=record_side)
                    for scene, (victim, time) in enumerate(zip(victims, times, strict=True)):
                        side = sides[scene] if sides and time > onset else ""
                        writer.writerow(dict(training_seed=config.seed, arm=config.fault_hint, side_hidden=int(hidden),
                                             layout_seed=layout_seed, scene=scene, mode=mode, onset=onset,
                                             victim=victim if mode != "clean" else "", side_at_onset=side,
                                             delivered=int(time <= HORIZON), steps_capped=min(time, HORIZON)))


def action_errors(seed, runs):
    actors = [load_actor(path, "cpu")[0] for path in runs]
    parent, cfg = load_actor(PARENTS / f"type_side_s{seed}", "cpu")
    records = []
    for layout_seed in LAYOUT_SEEDS:
        finished = torch.zeros(EPISODES, dtype=torch.bool)
        first_contact = torch.zeros_like(finished)
        targets = mask = None
        n = 0
        sse = [0.] * len(actors)

        def prepare(step, env, victims):
            nonlocal targets, mask
            crate = env.scenario.packages[0]
            if step:
                finished.logical_or_(crate.on_goal.bool())
            first_contact.logical_or_(active_contact(env.scenario))
            mask = (first_contact & ~finished)[:, None] & (torch.arange(cfg.n_agents) != victims[:, None])
            targets = torch.stack([push_policy(a, crate) for a in env.agents], dim=1)

        def act(td):
            nonlocal n
            out = parent(td)
            n += int(mask.sum())
            for i, actor in enumerate(actors):
                error = actor.get_dist(td).deterministic_sample[mask] - targets[mask]
                sse[i] += error.square().sum(dtype=torch.float64).item()
            out["agents", "action"] = torch.where(mask[..., None], targets, out["agents", "action"])
            return out

        evaluate(act, cfg, EPISODES, layout_seed, "adversarial", 0, BURST_LENGTH,
                 "cpu", before_action=prepare, fault_steps=BURST_LENGTH)
        if not n:
            raise ValueError("No fresh recovery states for action comparison")
        for name, value in zip(ARMS, sse, strict=True):
            records.append(dict(seed=seed, layout_seed=layout_seed, treatment=name,
                                healthy_actions=n, squared_error=value, components=2*n))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in SEEDS:
        runs = []
        for arm in ARMS:
            run = STUDY / f"{arm}_s{seed}"
            while args.wait and not run.is_dir():
                time.sleep(5)
            if not run.is_dir():
                raise FileNotFoundError(run)
            runs.append(run)
            dest = run / "fresh_scenes.csv"
            if not dest.exists():
                with tempfile.TemporaryDirectory(dir=run) as tmp:
                    stage = Path(tmp) / dest.name
                    evaluate_checkpoint(run, arm, seed, stage)
                    os.link(stage, dest)
        dest = STUDY / f"action_error_s{seed}.csv"
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=STUDY) as tmp:
                stage = Path(tmp) / dest.name
                write_csv(stage, action_errors(seed, runs))
                os.link(stage, dest)
        print(f"Evaluated both teachers for pair {seed}", flush=True)


if __name__ == "__main__":
    main()
