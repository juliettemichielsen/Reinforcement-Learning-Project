"""Run a shared actor on one robot at a time, with no simulator or teammate inputs."""

from types import SimpleNamespace

import torch

from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.common import fixed, weights
from experiments.handoff.evaluate import checkpoint, load
from experiments.handoff.policies import restore


class LocalPolicy:
    """Instantiate once per robot. Call reset() before the first action of every mission."""

    def __init__(self, setting="doorway", method="contact", seed=0):
        self.setting = setting
        self.method = method
        if method in ("script", "teacher", "mapush"):
            raise ValueError(
                "Use route for the local corner teacher. Global policies require the full evaluator."
            )
        if method in ("near", "contact", "track", "distill", "contact_bc") and setting != "doorway":
            raise ValueError("Doorway-only controller")
        if method in ("plain", "route"):
            self.net = load(setting, method, seed)[0]
        elif method in ("near", "track"):
            self.net = Tracker(weights("baseline"), THRESHOLD, contact=method == "near")
        else:
            self.net = restore(checkpoint(setting, method, seed), setting, method)
        self.reset()

    def reset(self):
        self.state = SimpleNamespace(
            name=self.setting, n=1, k=1, t=0, stopped=torch.zeros(1, dtype=torch.bool)
        )
        if self.method not in ("plain", "route"):
            self.net.reset(self.state)

    @torch.no_grad()
    def __call__(self, observation):
        x = torch.as_tensor(observation, dtype=torch.float32, device="cpu")
        if x.shape != (13,):
            raise ValueError("Expected one robot's 13-element noisy observation")
        self.state.obs = x.view(1, 1, 13)
        action = (
            fixed(self.state, self.method, self.net)
            if self.method in ("plain", "route")
            else self.net.act(self.state)
        )
        self.state.t += 1
        return action[0, 0]
