"""Four consecutive local observations for training and raw VMAS evaluation."""

import torch
from torch import nn
from torchrl.envs.transforms import CatFrames
from torchrl.modules import MultiAgentMLP


FRAME_COUNT = 4
OBSERVATION_KEY = ("agents", "observation")
FRAME_KEY = ("agents", "actor_frames")


def frame_transform():
    return CatFrames(
        N=FRAME_COUNT, dim=-1, padding="same", in_keys=[OBSERVATION_KEY], out_keys=[FRAME_KEY]
    )


def advance_frames(observation, previous=None):
    """Append one current observation. Pass None for the first frame of an episode."""
    if previous is None:
        return torch.cat([observation] * FRAME_COUNT, dim=-1)
    return torch.cat([previous[..., observation.shape[-1]:], observation], dim=-1)


class RepeatCurrentFrame(nn.Module):
    """Capacity-matched control with four identical copies of the current observation."""

    def forward(self, observation):
        return advance_frames(observation)


def initialize_from_nominal(actor, nominal_actor, checkpoint, *, extra_inputs=0):
    """Initialize from the local policy, ignoring appended hints or prepended history."""
    nominal_actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    source = next(m for m in nominal_actor.modules() if isinstance(m, MultiAgentMLP))
    target = next(m for m in actor.modules() if isinstance(m, MultiAgentMLP))
    weights = source.state_dict()
    destination = target.state_dict()
    if weights.keys() != destination.keys():
        raise ValueError("The nominal and target MLP layers differ.")
    # Only the first input matrix widens; hidden layers, biases and distribution
    # parameters carry over through the regular strict state-dict load.
    widened = [key for key, value in weights.items() if value.shape != destination[key].shape]
    if len(widened) != 1:
        raise ValueError("Expected one widened input matrix in the target actor.")
    key = widened[0]
    first = weights[key]
    if first.ndim != 2:
        raise ValueError("Expected a two-dimensional input weight matrix.")
    width = first.shape[1] + extra_inputs if extra_inputs else FRAME_COUNT * first.shape[1]
    if destination[key].shape != (first.shape[0], width):
        raise ValueError("Unexpected target width for the selected observation layout.")
    expanded = torch.zeros_like(destination[key])
    start = 0 if extra_inputs else width - first.shape[1]
    expanded[:, start:start + first.shape[1]].copy_(first)
    weights[key] = expanded
    target.load_state_dict(weights)
