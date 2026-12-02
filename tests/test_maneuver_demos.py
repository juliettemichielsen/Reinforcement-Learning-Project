"""Check the reset boundary, fault window, victim exclusion, and imitation gradient."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from experiments.protocol import DEMO_FRAMES, FRAMES_PER_BATCH, TOTAL_FRAMES, ppo_iterations, validated_run_config
from transport.maneuver_demos import DemonstrationLoss, load_demonstrations, recovery_mask
from transport.train import make_env, make_policy


class DemonstrationTests(unittest.TestCase):
    def test_trigger_follows_episode_and_only_early_opposing_fault(self):
        scenario = Namespace(onset=torch.tensor([0, 0, 75, 0, 0]),
                             episode_fault_mode=torch.tensor([3, 3, 3, 2, 3]),
                             elapsed=torch.tensor([6, 0, 75, 4, 75]),
                             faulty=torch.zeros(5, 4, dtype=torch.bool))
        scenario.faulty[:4, 1] = True
        with patch("transport.maneuver_demos.active_contact", return_value=torch.tensor([False, False, True, True, False])):
            triggered, use = recovery_mask(scenario, torch.ones(5, dtype=torch.bool))
        self.assertEqual(triggered.tolist(), [True, False, False, False, False])
        self.assertEqual(use[0].tolist(), [True, False, True, True])
        self.assertFalse(use[1:].any())

    def test_demonstrations_count_toward_the_same_total_budget(self):
        self.assertEqual(ppo_iterations("ordinary") * FRAMES_PER_BATCH, TOTAL_FRAMES)
        self.assertEqual(ppo_iterations("demonstrated") * FRAMES_PER_BATCH + DEMO_FRAMES, TOTAL_FRAMES)

    def test_resuming_rejects_duplicate_batch_even_with_correct_final_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "config.json").write_text(json.dumps({}))
            frames = list(range(FRAMES_PER_BATCH, TOTAL_FRAMES + 1, FRAMES_PER_BATCH))
            frames[0] = frames[1]
            (run / "log.csv").write_text("frames\n" + "\n".join(map(str, frames)))
            with self.assertRaisesRegex(ValueError, "Incomplete training log"):
                validated_run_config(run, 201, "ordinary")

    def test_empty_demonstration_bank_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp) / "bank.pt"
            torch.save(dict(frames=DEMO_FRAMES, healthy=torch.zeros(0, 4, dtype=torch.bool)), bank)
            with self.assertRaisesRegex(ValueError, "three healthy robots"):
                load_demonstrations(bank)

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
