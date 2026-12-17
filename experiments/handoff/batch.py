"""Track first delivery, entry and overrides on the shared fast VMAS simulator."""

import hashlib

import torch

from experiments.database.fast import Batch as Simulator


def fingerprint(scn):
    p = scn.packages[0]
    return hashlib.sha256(
        torch.stack([a.state.pos for a in [*scn.world.agents, p, p.goal]]).numpy().tobytes()
    ).hexdigest()[:16]


class Batch(Simulator):
    def __init__(self, row, n):
        super().__init__(row, n)
        self.hash = fingerprint(self.scn)
        self.stopped = torch.zeros(n, dtype=torch.bool)
        self.finish = torch.zeros(n, dtype=torch.long)
        self.cross = torch.zeros_like(self.finish)
        self.unforced = torch.zeros(n, self.k, dtype=torch.bool)

    def step(self, action):
        super().step(action)
        code = self.scn.fault_type
        self.unforced = (code > 0) & (code != 4)
        cross = self.scn.crate_through_door() if self.name == "doorway" else ~self.scn._before_turn()
        self.cross[(self.cross == 0) & cross & ~self.stopped] = self.t
        self.new = self.pkg.on_goal & ~self.stopped
        self.finish[self.new] = self.t
        self.stopped |= self.new
        return self.obs
