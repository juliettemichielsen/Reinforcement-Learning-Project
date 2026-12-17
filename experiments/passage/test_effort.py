import unittest

import torch

from experiments.handoff.batch import Batch
from experiments.longrun.recovery import Recovery
from experiments.passage.alignment import approach
from experiments.passage.effort import effort, masks, panel, rotate
from experiments.passage.measure import MeasuredBatch, policy, wall_gap


class TestEffort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.row = next(panel())[2]

    def test_side_switches_with_target_and_mirror(self):
        x = torch.zeros(1, 2, 13)
        x[..., 4:6] = torch.tensor([-0.5, -0.5])
        x[..., 6:8] = torch.tensor([0.04, -0.18])
        x[..., 11:13] = x[..., 6:8] + torch.tensor([0.2, 0.0])
        released = torch.tensor([[False, True]])
        for mirror in (1, -1):
            obs = x.clone()
            obs[..., [4, 6, 11]] *= mirror
            near, behind = masks(obs, released)
            self.assertTrue(near.all())
            self.assertEqual(behind.tolist(), [[True, False]])
            u = torch.full((1, 2, 2), 0.4)
            action, _ = effort(obs, released, u, "rear")
            torch.testing.assert_close(action, u * torch.tensor([[[1.6], [1.0]]]))
            obs[..., 6] = 0.5
            torch.testing.assert_close(effort(obs, released, u, "rear")[0], u)

    def test_rotation_preserves_count_for_every_eight_robot_mask(self):
        masks = (torch.arange(256)[:, None] & (1 << torch.arange(8))) > 0
        active = masks.repeat_interleave(256, dim=0)
        near = masks.repeat(256, 1)
        out = rotate(near, active)
        self.assertTrue(torch.equal(out.sum(1), (near & active).sum(1)))
        self.assertFalse((out & ~active).any())
        self.assertTrue(torch.equal(out[-256:], masks.roll(1, 1)))
        # Two active robots separated by released robots.
        self.assertTrue(torch.equal(rotate(masks[2:3], masks[10:11]), masks[8:9]))

    def test_controls(self):
        torch.manual_seed(10)
        x = 0.18 * torch.randn(200, 8, 13)
        u = torch.rand(200, 8, 2) * 2 - 1
        released = torch.rand(200, 8) > 0.5
        rear = effort(x, released, u, "rear")[1]
        front = effort(x, released, u, "front")[1]
        strong = effort(x, released, u, "strong")[1]
        rotate = effort(x, released, u, "rotate")[1]
        radial = effort(x, released, u, "radial")[0]
        self.assertFalse((rear & front).any())
        self.assertTrue(torch.equal(rear | front, strong))
        self.assertTrue(torch.equal(rear.sum(1), rotate.sum(1)))
        self.assertFalse((rotate & ~strong).any())
        self.assertLessEqual(float(radial.abs().max()), 1.0)
        torch.testing.assert_close(radial[..., 0] * u[..., 1], radial[..., 1] * u[..., 0])

    def test_wall_clearance_matches_vmas(self):
        b = Batch(self.row, 256)
        torch.manual_seed(36)
        b.pkg.state.pos[:] = torch.rand(256, 2) * torch.tensor([0.6, 2.0]) - torch.tensor(
            [0.3, 1.0]
        )
        truth = torch.stack([b.world.is_overlapping(b.pkg, post) for post in b.scn.walls], 1).any(1)
        self.assertTrue(truth.any() and (~truth).any())
        self.assertTrue(torch.equal(wall_gap(b) < 0, truth))

    def test_clear_release_threshold(self):
        b = Batch(self.row, 8)
        rear = policy(b, 0, "rear")[0]
        clear = policy(b, 0, "clear")[0]
        b.obs[..., 4:6] = torch.tensor([-0.45, -0.6])
        b.obs[..., 6:8] = torch.tensor([0.16, 0.0])
        b.obs[..., 11:13] = b.obs[..., 6:8]
        self.assertFalse(torch.equal(rear(b), clear(b)))
        b.t = 10
        b.obs[..., 11] -= 0.21
        torch.testing.assert_close(rear(b), clear(b))

    def test_strong_matches_reference_and_telemetry_does_not_change_simulation(self):
        a = Batch(self.row, 8)
        b = MeasuredBatch(self.row, 8)
        original = Recovery("strong")
        original.reset(a)
        candidate = policy(b, 0, "strong")[0]
        for _ in range(110):
            u, v = original.act(a), candidate(b)
            torch.testing.assert_close(u, v, atol=0, rtol=0)
            a.step(u)
            b.step(v)
            torch.testing.assert_close(a.obs, b.obs, atol=0, rtol=0)
            torch.testing.assert_close(b.drive, (v * b.u_scale).square().sum((1, 2)))

    def test_alignment_brakes_only_with_lateral_error_near_wall(self):
        x = torch.zeros(1, 4, 13)
        x[..., 4] = -0.7
        x[..., 11] = torch.tensor([0.65, 0.25, 0.25, 0.25])
        x[..., 7] = torch.tensor([0.12, 0.12, 0.03, 0.03])
        x[..., 9] = torch.tensor([0.0, 0.0, 0.0, 0.2])
        d = approach(x)
        self.assertGreater(float(d[0, 0, 0]), 0)
        self.assertLess(float(d[0, 1, 0]), 0)
        self.assertGreater(float(d[0, 2, 0]), 0)
        self.assertLess(float(d[0, 3, 0]), 0)
        x[..., [4, 6, 8, 11]] *= -1
        torch.testing.assert_close(approach(x), d * torch.tensor([-1.0, 1.0]))
