"""Confirm that local actors can train and deploy without privileged inputs."""

from argparse import Namespace
import unittest

import torch

from transport.actor_memory import OBSERVATION_KEY
from transport.position_teacher import HINT_KEY
from transport.student_distillation import TARGET, imitation_loss, label_rollout
from transport.train import make_env, make_policy


class StudentTests(unittest.TestCase):
    def setUp(self):
        cfg = Namespace(
            n_agents=4,
            seed=202,
            device="cpu",
            fault_mode="balanced",
            obs_faults=False,
            p_fault=0.25,
            max_steps=300,
            actor_memory="off",
            fault_hint=None,
            burst_faults=True,
            hidden=32,
        )
        self.env = make_env(cfg, 3, "cpu")
        self.addCleanup(self.env.close)
        self.student = make_policy(self.env, cfg, "cpu")
        cfg.fault_hint = "type_side"
        self.teacher = make_policy(self.env, cfg, "cpu").requires_grad_(False)

    def test_actions_need_only_one_robots_observation(self):
        data = self.env.reset()
        self.assertEqual(list(self.student.in_keys), [OBSERVATION_KEY])
        local = data.select(OBSERVATION_KEY)
        self.assertEqual(local[OBSERVATION_KEY].shape[-1], 11)
        expected = self.student.get_dist(local).deterministic_sample[:, 0].clone()
        data[OBSERVATION_KEY][:, 1:] += 10
        data[HINT_KEY].fill_(42)
        actual = self.student.get_dist(data).deterministic_sample[:, 0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_masking_labels_only_changes_the_teacher_query(self):
        data = self.env.reset()
        data["agents", "action"] = torch.randn(3, 4, 2)
        data[HINT_KEY].fill_(1)
        original = data.clone()
        neutral = data.clone()
        neutral[HINT_KEY].zero_()
        expected = self.teacher.get_dist(neutral).deterministic_sample
        label_rollout(self.teacher, data, mask_hint=True)
        torch.testing.assert_close(data[TARGET], expected)
        for key in (OBSERVATION_KEY, HINT_KEY, ("agents", "action"), ("agents", "info", "faulty")):
            self.assertTrue(torch.equal(original[key], data[key]))
        label_rollout(self.teacher, original)
        self.assertGreater((original[TARGET] - data[TARGET]).abs().max().item(), 0)

    def test_labels_preserve_executed_action_and_ignore_overridden_robot(self):
        data = self.env.reset()
        action = torch.randn(3, 4, 2)
        data["agents", "action"] = action.clone()
        label_rollout(self.teacher, data)
        torch.testing.assert_close(data["agents", "action"], action)
        expected = self.teacher.get_dist(data.select(OBSERVATION_KEY, HINT_KEY)).deterministic_sample
        torch.testing.assert_close(data[TARGET], expected)
        self.assertFalse(data[TARGET].requires_grad)
        data["agents", "info", "faulty"].zero_()
        data["agents", "info", "faulty"][:, 1] = 1
        data[TARGET][:, 1] = float("nan")
        data[HINT_KEY][0, :, 2] = 1
        loss = imitation_loss(self.student, data)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in self.student.parameters()))
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
