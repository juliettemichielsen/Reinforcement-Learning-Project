"""Roll out all three policies independently; compare actions on matched teacher states."""

import argparse
from pathlib import Path
import tempfile
import time

import torch

from transport.actor_memory import OBSERVATION_KEY
from experiments.protocol import CONDITIONS, EPISODES, HORIZON, PRIMARY, SEEDS, write_csv
from transport.position_teacher import BURST_LENGTH, active_contact, crate_side
from experiments.students.train import ARMS, FRESH, OUTPUT, source_teacher, verify
from transport.teacher_rollout import evaluate, load_actor


def evaluate_pair(seed, destination):
    actors = {}
    for arm in ARMS:
        run = OUTPUT / f"{arm}_s{seed}"
        verify(run, arm, seed)
        actor, cfg = load_actor(run, "cpu")
        if list(actor.in_keys) != [OBSERVATION_KEY]:
            raise ValueError(f"{arm} actor requests extra inputs: {actor.in_keys}")
        actors[arm] = actor, cfg
    actors["teacher"] = load_actor(source_teacher(seed), "cpu")
    scores, errors = [], []
    for layout in FRESH:
        for mode, onset in CONDITIONS:
            for arm, (actor, cfg) in actors.items():
                sides = [""] * EPISODES
                touched = torch.zeros(EPISODES, dtype=torch.bool)
                finished = torch.zeros_like(touched)
                mask = None
                counts = 0
                squared = {name: 0.0 for name in ARMS}
                probe = arm == "teacher" and (mode, onset) == PRIMARY

                def before(step, env, victims):
                    nonlocal sides, mask
                    if step == onset and mode != "clean":
                        sides = crate_side(env.scenario)[torch.arange(EPISODES), victims].int().tolist()
                    mask = None
                    if probe and step < BURST_LENGTH:
                        if step:
                            finished.logical_or_(env.scenario.packages[0].on_goal.bool())
                        touched.logical_or_(active_contact(env.scenario))
                        mask = (touched & ~finished)[:, None] & (
                            torch.arange(cfg.n_agents) != victims[:, None]
                        )

                def teacher_probe(td):
                    nonlocal counts
                    out = actor(td)
                    if mask is not None:
                        counts += int(mask.sum())
                        for name in ARMS:
                            predicted = (
                                actors[name][0].get_dist(td.select(OBSERVATION_KEY)).deterministic_sample
                            )
                            delta = predicted[mask] - out["agents", "action"][mask]
                            squared[name] += delta.square().sum(dtype=torch.float64).item()
                    return out

                victims, times = evaluate(
                    teacher_probe if probe else actor,
                    cfg,
                    EPISODES,
                    layout,
                    mode,
                    onset,
                    HORIZON,
                    "cpu",
                    fault_steps=BURST_LENGTH,
                    before_action=before,
                )
                for scene, (victim, steps) in enumerate(zip(victims, times, strict=True)):
                    scores.append(
                        dict(
                            seed=seed,
                            role=arm,
                            mode=mode,
                            onset=onset,
                            layout=layout,
                            scene=scene,
                            victim=victim if mode != "clean" else "",
                            side=sides[scene] if steps > onset else "",
                            delivered=int(steps <= HORIZON),
                            steps_capped=min(steps, HORIZON),
                        )
                    )
                if probe:
                    if not counts:
                        raise ValueError("No healthy recovery actions")
                    errors.extend(
                        dict(
                            seed=seed,
                            role=name,
                            layout=layout,
                            healthy_actions=counts,
                            squared_error=squared[name],
                        )
                        for name in ARMS
                    )
    write_csv(destination / "scenes.csv", scores)
    write_csv(destination / "actions.csv", errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    for seed in SEEDS:
        destination = OUTPUT / f"eval_s{seed}"
        if destination.exists():
            continue
        for arm in ARMS:
            run = OUTPUT / f"{arm}_s{seed}"
            while args.wait and not run.is_dir():
                time.sleep(5)
            if not run.is_dir():
                raise FileNotFoundError(run)
        with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
            stage = Path(tmp) / "evaluation"
            stage.mkdir()
            evaluate_pair(seed, stage)
            stage.rename(destination)
        print(f"Evaluated pair {seed}", flush=True)
