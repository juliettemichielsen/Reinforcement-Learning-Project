"""Collect genuine expert actions during the measured recovery window."""
import torch
from tensordict import TensorDict
from tensordict.nn import InteractionType, set_interaction_type

from transport.actor_memory import OBSERVATION_KEY
from transport.position_teacher import BURST_LENGTH, HINT_KEY, active_contact
from transport.watch import push_policy

DEMO_FRAMES = 120_000
DEMO_BATCH = 256


def recovery_mask(scenario, triggered):
    active = (scenario.onset == 0) & (scenario.episode_fault_mode == 3) & scenario.faulty.any(1)
    # elapsed == 0 includes partial resets of individual simulator rows.
    triggered = active & ((triggered & (scenario.elapsed != 0)) | active_contact(scenario))
    return triggered, triggered[:, None] & ~scenario.faulty


def healthy_demo_mask(scenario, triggered):
    """Use a sham schedule to select three demonstrators on fully functioning teams."""
    if not scenario.healthy_team or scenario.faulty.any() or scenario.hint.any():
        raise ValueError("Healthy demonstrations require fully functional drives and zero hints")
    window = (scenario.onset == 0) & (scenario.episode_fault_mode == 3) & (scenario.elapsed < BURST_LENGTH)
    touching = torch.stack([scenario.world.is_overlapping(a, scenario.packages[0]).bool()
                            for a in scenario.world.agents], dim=1)
    contact = (touching & scenario.selected).any(1)
    triggered = window & ((triggered & (scenario.elapsed != 0)) | contact)
    return triggered, triggered[:, None] & ~scenario.selected


@torch.no_grad()
def collect(actor, env, frames, *, healthy_bank=False):
    scenario = env.base_env._env.scenario
    n = scenario.world.batch_dim
    if frames % n:
        raise ValueError("The demonstration budget must contain complete parallel steps")
    td = env.reset()
    triggered = torch.zeros(n, dtype=torch.bool)
    data = {k: [] for k in ("obs", "hint", "target", "healthy")}
    select = healthy_demo_mask if healthy_bank else recovery_mask
    with set_interaction_type(InteractionType.DETERMINISTIC):
        for _ in range(frames // n):
            triggered, mask = select(scenario, triggered)
            acted = actor(td)
            if triggered.any():
                expert = torch.stack([push_policy(a, scenario.packages[0])
                                      for a in scenario.world.agents], dim=1)
                acted["agents", "action"] = torch.where(mask[..., None], expert, acted["agents", "action"])
                for k, value in (("obs", td[OBSERVATION_KEY]), ("hint", td[HINT_KEY]),
                                 ("target", expert), ("healthy", mask)):
                    data[k].append(value[triggered])
            _, td = env.step_and_maybe_reset(acted)
    if not data["target"]:
        raise ValueError("No eligible demonstration frames occurred")
    return {**{k: torch.cat(v) for k, v in data.items()}, "frames": frames, "healthy_bank": healthy_bank}


def load_demonstrations(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    mask = data["healthy"]
    if data["frames"] != DEMO_FRAMES or mask.dtype != torch.bool or mask.ndim != 2:
        raise ValueError(f"Invalid demonstration budget or mask in {path}")
    rows = len(mask)
    if (not rows or mask.shape[1] != 4 or not mask.sum(1).eq(3).all()
            or data["obs"].shape != (rows, 4, 11) or data["hint"].shape != (rows, 4, 4)
            or data["target"].shape != (rows, 4, 2)):
        raise ValueError(f"Expected three healthy robots per maneuver frame in {path}")
    actions = data["target"][mask]
    valid_hint = (data["hint"].eq(0).all() if data.get("healthy_bank", False)
                  else data["hint"][..., 2].eq(1).all())
    if not valid_hint or not actions.abs().le(1.00001).all():
        raise ValueError(f"Invalid demonstration hint or expert action in {path}")
    return data


class DemonstrationLoss:
    def __init__(self, path, seed):
        self.data = load_demonstrations(path)
        self.indices = self.data["healthy"].nonzero()
        self.rng = torch.Generator().manual_seed(seed)

    def __call__(self, actor):
        chosen = torch.randint(len(self.indices), (DEMO_BATCH,), generator=self.rng)
        rows, agents = self.indices[chosen].unbind(1)
        td = TensorDict({"agents": {"observation": self.data["obs"][rows],
                                    "info": {"team_hint": self.data["hint"][rows]}}},
                        batch_size=[DEMO_BATCH])
        action = actor.get_dist(td).deterministic_sample
        return (action[torch.arange(DEMO_BATCH), agents] - self.data["target"][rows, agents]).square().mean()
