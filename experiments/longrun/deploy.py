"""One instance per robot, with only a local 13-channel sensor vector at inference."""

from copy import deepcopy
from types import SimpleNamespace

import torch

from experiments.longrun.base import EXTRA, LEARNED, K
from experiments.longrun.score import PLAIN, load


class Robot:
    def __init__(self, setting="doorway", method="gru", seed=0, index=32):
        if setting not in K or method == "mapush":
            raise ValueError("Choose a decentralized method on doorway or corner")
        allowed = PLAIN + LEARNED + (EXTRA + ("reset", "strong") if setting == "doorway" else ())
        if method not in allowed:
            raise ValueError(f"Unsupported method {method} on {setting}")
        self.setting = setting
        # Each controller holds mutable state. The scorer caches one model per checkpoint.
        self.net = deepcopy(load(setting, method, -1 if method == "strong" else seed, index)[0])
        self.reset()

    def reset(self):
        self.state = SimpleNamespace(
            name=self.setting,
            n=1,
            k=1,
            t=0,
            obs=torch.zeros(1, 1, 13),
            stopped=torch.zeros(1, dtype=torch.bool),
        )
        self.net.reset(self.state)

    @torch.no_grad()
    def __call__(self, observation):
        obs = torch.as_tensor(observation, dtype=torch.float32, device="cpu")
        if obs.shape != (13,):
            raise ValueError("Expected one noisy 13-channel observation")
        self.state.obs = obs.reshape(1, 1, 13)
        u = self.net.act(self.state)
        self.state.t += 1
        return u[0, 0].clone()
