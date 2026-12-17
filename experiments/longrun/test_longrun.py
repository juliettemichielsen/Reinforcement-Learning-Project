"""Checks independent of the rollout archive. Run from the benchmark directory."""

import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torchrl.objectives.value.functional import generalized_advantage_estimate

from experiments.longrun import base
from experiments.longrun.deploy import Robot
from experiments.longrun.plain import Plain, gae, rollout
from experiments.longrun.recovery import OPP, Recovery, schedule
from experiments.longrun.report import auc, interval
from experiments.longrun.score import panel, plan, teams


class TestLearning(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_objective_advantages(self):
        v = torch.randn(25, 7, 1)
        r = torch.randn(25, 7, 8)
        done = torch.rand(25, 7) < 0.2
        done[-1] = True
        result = gae(r, v, done)
        ref, ret = generalized_advantage_estimate(
            0.99,
            0.9,
            v.expand_as(r),
            v.roll(-1, 0).expand_as(r),
            r,
            done[:, :, None].expand_as(r),
            time_dim=0,
        )
        torch.testing.assert_close(result, ref)
        torch.testing.assert_close(result + v, ret)

    def test_raw_scores(self):
        m = Plain("doorway")
        r = panel("doorway")[0]
        m.preimage = True
        torch.manual_seed(7)
        (x, u, p, a, ret), _ = rollout(m, r, 8, 20)
        m.preimage = False
        torch.manual_seed(7)
        (xx, act, _, aa, rr), _ = rollout(m, r, 8, 20)
        for a1, a2 in [(x, xx), (a, aa), (ret, rr), (m.dist(x).transforms[0](u), act)]:
            torch.testing.assert_close(a1, a2)
        torch.testing.assert_close(m.dist(x).base_dist.log_prob(u), p, atol=0.00001, rtol=0.00001)

    def test_schedule(self):
        for seed in range(5):
            rows = schedule(seed)
            self.assertEqual(200, len(rows))
            self.assertEqual({"train"}, {r["split"] for r in rows})
            for i in range(0, len(rows), 5):
                self.assertEqual(rows[i]["faults"], "healthy")
                self.assertEqual(rows[i + 1]["faults"], OPP)
                for key in ("geometry", "noise", "seed"):
                    self.assertEqual(rows[i][key], rows[i + 1][key])

    def test_locked_plan(self):
        jobs = list(plan())
        self.assertEqual(120, len(set(teams())))
        self.assertEqual(8976, len({j[0] for j in jobs}))
        self.assertEqual(3840, sum(j[-1] == 32 for j in jobs))
        self.assertEqual([50, 100, 150, 200], base.MARKS[7::8])
        for name in base.K:
            self.assertEqual({"dev"}, {r["split"] for r in panel(name)})

    def test_single_robot(self):
        with torch.no_grad():
            for arm in ("gru", "memoryless", "strong", "reset"):
                m = Recovery(arm)
                b = SimpleNamespace(
                    name="doorway",
                    n=1,
                    k=3,
                    t=0,
                    obs=torch.zeros(1, 3, 13),
                    stopped=torch.zeros(1, dtype=torch.bool),
                )
                m.reset(b)
                with patch("experiments.longrun.deploy.load", return_value=(m, "")):
                    robots = [Robot(method=arm) for _ in range(3)]
                xs = torch.randn(31, 3, 13) * 0.2
                for t, x in enumerate(xs):
                    b.obs = x.unsqueeze(0)
                    b.t = t
                    u = m.act(b)
                    y = torch.stack([r(z) for r, z in zip(robots, x)])
                    torch.testing.assert_close(u[0], y, atol=2e-5, rtol=2e-5)
                    self.assertLessEqual(float(u.abs().max()), 1.0)
                    if arm != "strong" and t < 10:
                        self.assertFalse(m.gate.any())
                robots[0].reset()
                self.assertIsNone(robots[0].net.h)
                self.assertEqual(31, robots[1].state.t)

    def test_state(self):
        m = Plain("corner")
        opt = torch.optim.Adam(m.parameters())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            base.state(path, 25, m, [opt])
            a, b = random.random(), torch.rand(4)
            other = Plain("corner")
            slot = base.resume(path, other, [torch.optim.Adam(other.parameters())])
            self.assertEqual(25, slot["i"])
            self.assertEqual(a, random.random())
            torch.testing.assert_close(b, torch.rand(4))
            for p, q in zip(m.parameters(), other.parameters()):
                torch.testing.assert_close(p, q)

    def test_statistics(self):
        self.assertEqual(0.5, auc(np.array([1.0, 2.0]), np.array([1.0, 2.0])))
        self.assertEqual(1.0, auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])))
        self.assertEqual((1.0, 1.0, 1.0), interval([1.0] * 5))
        self.assertGreater(interval([-4.0, -2.0, 0.0, 2.0, 4.0])[-1], 2.0)


if __name__ == "__main__":
    unittest.main()
