"""Load a trained actor and replay matched fault schedules with deterministic actions."""

import argparse
import json

import torch
import vmas
from tensordict import TensorDict
from tensordict.nn import InteractionType, set_interaction_type

from transport.faulty_transport import FaultyTransport
from transport.train import make_env, make_policy
from transport.position_teacher import CONTACT_HINT, HINT_KEY, active_contact, physical_hint, team_hint


def load_actor(run_dir, device):
    config = argparse.Namespace(**json.loads((run_dir / "config.json").read_text()))
    if config.obs_faults:
        raise ValueError("This comparison requires actors with local observations only.")
    spec_env = make_env(config, 1, device)
    try:
        actor = make_policy(spec_env, config, device)
        actor.load_state_dict(torch.load(run_dir / "policy.pt", map_location=device, weights_only=True))
    finally:
        spec_env.close()
    return actor.eval(), config


@torch.no_grad()
def evaluate(actor, config, episodes, seed, mode, onset, horizon, device, *,
             fault_steps, hide_side=False, before_action=None, hide_physical=False):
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
    previous_contact = torch.zeros(episodes, dtype=torch.bool, device=device)
    with set_interaction_type(InteractionType.DETERMINISTIC):
        for step in range(horizon):
            if mode != "clean" and step == onset:
                env.scenario.faulty[env_ids, victims.to(device)] = True
            if mode != "clean" and step == onset + fault_steps:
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
            actions = actor(td).get(("agents", "action")).unbind(dim=1)
            observations, _, _, info = env.step(list(actions))
            delivered = info[0]["success"].bool().reshape(episodes)
            first_delivery.masked_fill_(delivered & (first_delivery > horizon), step + 1)
    return victims.tolist(), first_delivery.tolist()
