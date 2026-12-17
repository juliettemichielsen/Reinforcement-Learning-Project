"""Doorway probe that delays forward pressure while the crate is laterally misaligned."""

import torch

from experiments.handoff.approach import THRESHOLD, direction, line_up
from experiments.handoff.common import actor, weights


def approach(x):
    """Uses local relative positions and crate velocity, with no width observation."""
    target = direction(x, "track")
    q = x[..., 6:8] - x[..., 11:13]
    sign = (q[..., 0] - x[..., 4]).sign()
    # Under simulator drag, coast distance with no net force is dt * .75 / .25 times speed.
    coast = q + 0.30 * x[..., 8:10]
    error = coast[..., 1].abs()
    limit = 1.55 * (-0.255 - coast[..., 0] * sign)
    forward = target[..., 0] * sign
    softened = torch.minimum(forward, limit.clamp_min(-0.25))
    target[..., 0] = sign * torch.where(error > 0.06, softened, forward)
    return target


class Alignment:
    def __init__(self, b):
        self.base = weights("baseline")
        self.released = torch.zeros_like(b.obs[..., 0], dtype=torch.bool)

    def __call__(self, b):
        x = b.obs
        if b.t % 10 == 0:
            q = x[..., 6] - x[..., 11]
            self.released |= (q * (q - x[..., 4]).sign() > THRESHOLD) & ~b.stopped[:, None]
        d = approach(x)
        target = torch.where(self.released[..., None], -x[..., 4:6], d)
        z = x[..., :11].clone()
        z[..., 4:6] = -target
        close = x[..., 6:8].norm(dim=-1) < 0.26
        u = torch.where((close | self.released)[..., None], actor(z, self.base), line_up(x, d))
        use = close & ((x[..., 6:8] * target).sum(-1) > 0)
        return torch.where(use[..., None], (1.6 * u).clamp(-1, 1), u)
