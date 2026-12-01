"""Check the reset boundary, fault window, victim exclusion, and imitation gradient."""
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from maneuver_demos import DEMO_FRAMES, DemonstrationLoss, recovery_mask
from train import make_env, make_policy


class DemonstrationTests(unittest.TestCase):
    def test_trigger_follows_episode_and_only_early_opposing_fault(self):
        scenario = Namespace(onset=torch.tensor([0, 0, 75, 0, 0]),
                             episode_fault_mode=torch.tensor([3, 3, 3, 2, 3]),
                             elapsed=torch.tensor([6, 0, 75, 4, 75]),
                             faulty=torch.zeros(5, 4, dtype=torch.bool))
        scenario.faulty[:4, 1] = True
        with patch("maneuver_demos.active_contact", return_value=torch.tensor([False, False, True, True, False])):
            triggered, use = recovery_mask(scenario, torch.ones(5, dtype=torch.bool))
        self.assertEqual(triggered.tolist(), [True, False, False, False, False])
        self.assertEqual(use[0].tolist(), [True, False, True, True])
        self.assertFalse(use[1:].any())

    def test_only_executed_healthy_actions_enter_supervision(self):
        args = Namespace(n_agents=4, seed=999, device="cpu", fault_mode="balanced", obs_faults=False,
                         p_fault=.25, max_steps=300, actor_memory="off", fault_hint="type_side", hidden=32)
        env = make_env(args, 2, "cpu")
        self.addCleanup(env.close)
        policy = make_policy(env, args, "cpu")
        healthy = torch.tensor([[True, False, True, True], [True, True, False, True]])
        target = torch.ones(2, 4, 2)
        target[~healthy] = float("nan")
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank.pt"
            torch.save(dict(frames=DEMO_FRAMES, obs=torch.zeros(2, 4, 11), hint=torch.ones(2, 4, 4),
                            healthy=healthy, target=target), bank)
            fit = DemonstrationLoss(bank, 12)
            loss = fit(policy)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters()))
