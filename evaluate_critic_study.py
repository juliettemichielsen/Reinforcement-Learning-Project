"""Evaluate decentralized actors on matched fault schedules and save scene-level outcomes."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import torch
import vmas
from tensordict import TensorDict
from tensordict.nn import InteractionType, set_interaction_type

from actor_memory import FRAME_KEY, advance_frames
from faulty_transport import FaultyTransport
from train import make_env, make_policy
from position_teacher import CONTACT_HINT, HINT_KEY, active_contact, physical_hint, team_hint


def load_actor(run_dir, device, *, checkpoint_name="policy.pt"):
    config = argparse.Namespace(**json.loads((run_dir / "config.json").read_text()))
    if config.obs_faults:
        raise ValueError("This comparison requires actors with local observations only.")
    spec_env = make_env(config, 1, device)
    try:
        actor = make_policy(spec_env, config, device)
        actor.load_state_dict(torch.load(run_dir / checkpoint_name, map_location=device))
    finally:
        spec_env.close()
    return actor.eval(), config


@torch.no_grad()
def evaluate(actor, config, episodes, seed, mode, onset, horizon, device, trace=None,
             mask_history_at=None, fault_steps=None, *, hide_side=False, before_action=None, hide_physical=False, observe_reward=None):
    # The same simulator seed regenerates the layouts. Victim selection uses an
    # independent generator so it cannot shift the layout or action-noise stream.
    env = vmas.make_env(
        scenario=FaultyTransport(), num_envs=episodes, n_agents=config.n_agents,
        continuous_actions=True, device=device, seed=seed, n_faulty=0,
        fault_mode="frozen" if mode == "clean" else mode,
    )
    observations = env.reset()
    victims = torch.randint(config.n_agents, (episodes,), generator=torch.Generator().manual_seed(seed + 1))
    env_ids = torch.arange(episodes, device=device)
    first_delivery = torch.full((episodes,), horizon + 1, device=device, dtype=torch.long)
    frames = None
    previous_contact = torch.zeros(episodes, dtype=torch.bool, device=device)
    if trace is not None:
        trace(0, env)
    with set_interaction_type(InteractionType.DETERMINISTIC):
        for step in range(horizon):
            if mode != "clean" and step == onset:
                env.scenario.faulty[env_ids, victims.to(device)] = True
            if mode != "clean" and fault_steps is not None and step == onset + fault_steps:
                env.scenario.faulty[env_ids, victims.to(device)] = False
            obs = torch.stack(observations, dim=1)
            td = TensorDict({"agents": {"observation": obs}}, batch_size=[episodes], device=device)
            if getattr(config, "fault_hint", None):
                hint = team_hint(env.scenario)
                if hide_side:
                    hint[:, 3] = 0
                if config.fault_hint == CONTACT_HINT:
                    physical = physical_hint(env.scenario, previous_contact)
                    hint = torch.cat([hint, torch.zeros_like(physical) if hide_physical else physical], dim=-1)
                    previous_contact = active_contact(env.scenario)
                td.set(HINT_KEY, hint[:, None].expand(-1, config.n_agents, -1))
            if before_action is not None:
                before_action(step, env, victims)
            if getattr(config, "actor_memory", "off") == "history":
                frames = advance_frames(obs, frames)
                if mask_history_at is not None and step >= mask_history_at:
                    td.set(FRAME_KEY, advance_frames(obs))
                else:
                    td.set(FRAME_KEY, frames)
            actions = actor(td).get(("agents", "action")).unbind(dim=1)
            observations, rewards, _, info = env.step(list(actions))
            if observe_reward is not None:
                observe_reward(step, rewards, env)
            delivered = info[0]["success"].bool().reshape(episodes)
            first_delivery.masked_fill_(delivered & (first_delivery > horizon), step + 1)
            if trace is not None:
                trace(step + 1, env)
    return victims.tolist(), first_delivery.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Paths to run directories")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7101, 7201])
    parser.add_argument("--episodes", type=int, default=200, help="Scenes per evaluation seed")
    parser.add_argument("--onsets", type=int, nargs="+", default=[0, 75], help="Completed steps before fault")
    parser.add_argument("--horizon", type=int, default=300)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mask-history-at", type=int, help="Replace older frames with the current frame from this step")
    parser.add_argument("--fault-steps", type=int, help="Restore normal drive after this many affected actions")
    parser.add_argument("--out", type=Path, required=True, help="New CSV path")
    args = parser.parse_args()
    if args.episodes < 1 or args.horizon < 1 or any(t < 0 or t >= args.horizon for t in args.onsets):
        parser.error("Use positive episodes and horizon, and onsets within the episode.")
    if args.mask_history_at is not None and not 0 <= args.mask_history_at < args.horizon:
        parser.error("History masking must begin within the episode.")
    if args.fault_steps is not None and (args.fault_steps <= 0 or any(t + args.fault_steps > args.horizon for t in args.onsets)):
        parser.error("The requested fault interval must fit within the episode at every onset.")
    conditions = [("clean", 0)] + [
        (mode, onset) for onset in args.onsets for mode in ("frozen", "random", "adversarial")
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp_dir:
        staged = Path(temp_dir) / "scenes.csv"
        with staged.open("w", newline="") as stream:
            writer = csv.writer(stream)
            extra_columns = ["fault_steps"] if args.fault_steps is not None else []
            writer.writerow(["run", "training_seed", "eval_seed", "scene", "mode", "onset", "victim",
                             "delivered", "steps_capped", "mask_history_at", *extra_columns])
            for run_dir in args.runs:
                actor, config = load_actor(run_dir, args.device)
                if args.mask_history_at is not None and getattr(config, "actor_memory", "off") != "history":
                    parser.error("History removal requires a history-trained checkpoint.")
                for seed in args.seeds:
                    for mode, onset in conditions:
                        victims, steps = evaluate(actor, config, args.episodes, seed, mode,
                                                  onset, args.horizon, args.device,
                                                  mask_history_at=args.mask_history_at, fault_steps=args.fault_steps)
                        for scene, (victim, step) in enumerate(zip(victims, steps)):
                            writer.writerow([run_dir.name, config.seed, seed, scene, mode, onset,
                                             victim if mode != "clean" else "",
                                             int(step <= args.horizon), min(step, args.horizon),
                                             args.mask_history_at, *([args.fault_steps] if extra_columns else [])])
                        stream.flush()
        # Publish the complete CSV without overwriting a concurrent evaluation.
        os.link(staged, args.out)


if __name__ == "__main__":
    main()
