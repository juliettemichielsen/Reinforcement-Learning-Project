"""Steer an existing open-floor MAPPO actor around a corner using only its local observations."""

import torch


def redirect(obs, switch=-0.20):
    """Use the two original crate-minus-goal channels for a virtual target.

    Each robot estimates its own progress from plain MAPPO's noisy 13 inputs.
    The entry direction follows from the sign of the corner x coordinate.
    """
    if obs.shape[-1] != 13:
        raise ValueError("Expected 11 transport channels followed by the two relative corner coordinates")
    corner = obs[..., 11:13]
    sx = (obs[..., :1] + corner[..., :1]).sign()
    rel = obs[..., 6:8] - corner
    before = rel[..., :1] * sx < switch
    via = rel.clone()
    via[..., :1] -= 0.15 * sx
    x = obs[..., :11].clone()
    x[..., 4:6] = torch.where(before, via, x[..., 4:6])
    return x
