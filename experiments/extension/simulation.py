"""Record local policy history and team outcomes for paired simulations."""

import numpy as np
import torch

from experiments.after_fault.forks import N, history
from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.common import weights
from experiments.passage.effort import masks
from experiments.passage.measure import MeasuredBatch, wall_gap

BASE = 1.6


class Simulation:
    def __init__(self, row, actor):
        self.b = MeasuredBatch(row, N)
        self.rule = Tracker(weights(actor), THRESHOLD, contact=True)
        self.rule.reset(self.b)
        self.frames, self.commands = [], []
        self.drive = torch.zeros(N)
        self.wall = torch.zeros(N, dtype=torch.int32)

    def features(self, u):
        # First 19 inputs are current state, handoff and command.
        x = history(self.frames, self.rule.release)
        return torch.cat([x[..., :17], u, x[..., 17:], *self.commands[-5:]], -1)

    def observe(self):
        b = self.b
        u = self.rule.act(b)
        if b.t % 10 == 0:
            self.frames = (self.frames + [b.obs])[-6:]
        near, back = masks(b.obs, self.rule.release > 0)
        return u, near & back

    def step(self, u):
        b = self.b
        if b.t % 10 == 0:
            self.commands = (self.commands + [u])[-5:]
        live = ~b.stopped
        b.step(u)
        self.drive += live * b.drive
        self.wall += live & (wall_gap(b) < 0)

    def result(self):
        return np.stack([self.b.finish.numpy(), self.wall.numpy(), self.drive.numpy()], -1)
