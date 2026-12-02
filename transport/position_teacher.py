"""Actor-only information and matched 75-action failures for the position experiment."""

import torch
from torch import nn

from transport.faulty_transport import FaultyTransport

BURST_LENGTH = 75
HINT_KEY = ("agents", "info", "team_hint")
HINT_WIDTH = 4  # frozen, random, opposing, signed side


CONTACT_HINT = "type_side_contact"


def crate_side(scenario):
    """Side of each robot relative to the line through the crate perpendicular to its goal."""
    crate = scenario.packages[0]
    positions = torch.stack([agent.state.pos for agent in scenario.world.agents], dim=1)
    projection = ((positions - crate.state.pos[:, None]) *
                  (crate.goal.state.pos - crate.state.pos)[:, None]).sum(-1)
    return torch.where(projection < 0, -1.0, 1.0)


def team_hint(scenario):
    """One active robot per scene. Healthy scenes have four zeros."""
    mask = scenario.faulty
    active_mode = scenario.episode_fault_mode * mask.any(dim=1)
    side = (crate_side(scenario) * mask).sum(dim=1)
    return torch.stack([active_mode == 1, active_mode == 2, active_mode == 3, side], dim=-1)


def active_contact(scenario):
    crate = scenario.packages[0]
    overlap = torch.stack([scenario.world.is_overlapping(agent, crate).bool()
                           for agent in scenario.world.agents], dim=1)
    return (overlap & scenario.faulty).any(dim=1)


def physical_hint(scenario, previous_contact):
    crate = scenario.packages[0]
    distances = torch.stack([(agent.state.pos - crate.state.pos).norm(dim=-1)
                             for agent in scenario.world.agents], dim=1)
    distance = (distances * scenario.faulty).sum(dim=1)
    previous = previous_contact & scenario.faulty.any(dim=1)
    return torch.stack([distance, previous], dim=-1)


class BurstTransport(FaultyTransport):
    """Advance the fault schedule after physics, before the next observation and mask."""

    def make_world(self, batch_dim, device, **kwargs):
        if kwargs.get("fault_mode") != "balanced":
            raise ValueError("Burst training requires balanced clean/single-fault episodes.")
        self.healthy_team = kwargs.pop("healthy_team", False)
        world = super().make_world(batch_dim, device, **kwargs)
        self.elapsed = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.onset = torch.zeros_like(self.elapsed)
        self.selected = torch.zeros_like(self.faulty)
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        rows = slice(None) if env_index is None else slice(env_index, env_index + 1)
        self.selected[rows] = self.faulty[rows]
        self.elapsed[rows] = 0
        self.onset[rows] = BURST_LENGTH * torch.randint(
            2, self.onset[rows].shape, device=self.world.device)
        self._update_fault()

    def post_step(self):
        super().post_step()
        self.elapsed += 1
        self._update_fault()

    def _update_fault(self):
        active = (self.onset <= self.elapsed) & (self.elapsed < self.onset + BURST_LENGTH)
        self.faulty.copy_(self.selected & active[:, None])
        if self.healthy_team:
            self.faulty.zero_()
        self.hint = team_hint(self)

    def info(self, agent):
        return {**super().info(agent), "team_hint": self.hint}


class ContactBurstTransport(BurstTransport):
    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)
        self.previous_contact = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        return world

    def reset_world_at(self, env_index=None):
        self.previous_contact[slice(None) if env_index is None else env_index] = False
        super().reset_world_at(env_index)

    def pre_step(self):
        super().pre_step()
        self.previous_contact.copy_(active_contact(self))

    def _update_fault(self):
        super()._update_fault()
        self.hint = torch.cat([self.hint, physical_hint(self, self.previous_contact)], dim=-1)


class HintedActor(nn.Module):
    """Both arms have identical weights at initialization and the same input width."""

    def __init__(self, network, show_side, *, contact_projection_width=None):
        super().__init__()
        self.network = network
        self.show_side = show_side
        self.physical_projection = (None if contact_projection_width is None else
                                    nn.Parameter(torch.zeros(2, contact_projection_width)))

    def forward(self, observation, hint):
        if self.physical_projection is not None:
            base = torch.cat([observation, hint[..., :HINT_WIDTH]], dim=-1)
            return self.network(base + hint[..., HINT_WIDTH:] @ self.physical_projection)
        if not self.show_side:
            hint = torch.cat((hint[..., :3], torch.zeros_like(hint[..., 3:])), dim=-1)
        return self.network(torch.cat((observation, hint), dim=-1))
