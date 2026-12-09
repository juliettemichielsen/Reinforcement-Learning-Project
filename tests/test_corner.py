"""Checks for the corner scenario: IDs, mirrors, walls, observations and partial resets."""
import unittest

import torch

from experiments.scenarios.corner_check import corner_aim, push_towards
from transport.corner import make_corner_env, parse_scenario_id, scenario_id


def inside_corridor(scn):
    """True where the crate centre lies inside the L-shaped corridor (un-flipped coordinates)."""
    x, y = scn._local(scn.packages[0].state.pos).unbind(-1)
    xc, yc, w1, w2 = scn.corner_x, scn.corner_y, scn.width, scn.exit_width
    tol = 0.02
    entry = (y > yc - w1 / 2 - tol) & (y < yc + w1 / 2 + tol) & (x < xc + w2 / 2 + tol)
    exit_leg = (x > xc - w2 / 2 - tol) & (x < xc + w2 / 2 + tol) & (y > yc - w1 / 2 - tol)
    return entry | exit_leg


class CornerTests(unittest.TestCase):
    def test_scenario_id_round_trip(self):
        sid = scenario_id(0.7, 0.45, 0.5, mirror=3, seed=12)
        self.assertEqual(sid, "corner_w0.70_e0.45_l0.50_m3_s12")
        geom, seed = parse_scenario_id(sid)
        self.assertEqual(seed, 12)
        self.assertEqual(scenario_id(**geom, seed=seed), sid)

    def test_same_id_same_mission(self):
        sid = "corner_w0.60_e0.60_l0.30_m1_s5"
        # the seed is applied when the env is built, so build-and-reset one at a time
        a = make_corner_env(sid, num_envs=4, torchrl=False); a.reset()
        b = make_corner_env(sid, num_envs=4, torchrl=False); b.reset()
        for ea, eb in zip(a.scenario.world.entities, b.scenario.world.entities):
            self.assertTrue(torch.equal(ea.state.pos, eb.state.pos))

    def test_mirror_flips_whole_layout(self):
        base = make_corner_env("corner_w0.70_e0.70_l0.30_m0_s3", num_envs=4, torchrl=False); base.reset()
        both = make_corner_env("corner_w0.70_e0.70_l0.30_m3_s3", num_envs=4, torchrl=False); both.reset()
        for e0, e3 in zip(base.scenario.world.entities, both.scenario.world.entities):
            self.assertTrue(torch.allclose(e0.state.pos, -e3.state.pos))

    def test_crate_stays_inside_walls(self):
        # scripted team plus one wrong-way robot, all four layouts in one batch
        env = make_corner_env("corner_w0.50_e0.50_l0.30_m0_s1", num_envs=40, torchrl=False,
                              n_faulty=1, fault_mode="adversarial")
        env.scenario.mirror = -1
        env.reset()
        scn = env.scenario
        for _ in range(300):
            env.step([push_towards(a, scn.packages[0], corner_aim(scn)) for a in env.agents])
            self.assertTrue(inside_corridor(scn).all())

    def test_exit_narrower_than_crate_is_impossible(self):
        env = make_corner_env("corner_w0.70_e0.25_l0.30_m0_s0", num_envs=20, torchrl=False)
        env.reset()
        scn = env.scenario
        for _ in range(300):
            env.step([push_towards(a, scn.packages[0], corner_aim(scn)) for a in env.agents])
            self.assertFalse(scn.crate_turned().any())
            self.assertFalse(scn.packages[0].on_goal.any())

    def test_corner_observation_is_optional(self):
        plain = make_corner_env("corner_w0.70_e0.70_l0.30_m0_s0", num_envs=2, torchrl=False)
        seen = make_corner_env("corner_w0.70_e0.70_l0.30_m2_s0", num_envs=2, torchrl=False, obs_corner=True)
        self.assertEqual(plain.reset()[0].shape[-1], 11)
        obs = seen.reset()
        scn = seen.scenario
        for agent, o in zip(seen.agents, obs):
            self.assertEqual(o.shape[-1], 13)
            self.assertTrue(torch.allclose(o[:, -2:], scn.corner_centre - agent.state.pos))

    def test_partial_reset_keeps_other_rows(self):
        env = make_corner_env("corner_w0.70_e0.70_l0.30_m0_s2", num_envs=3, torchrl=False)
        env.scenario.mirror = -1
        env.reset()
        scn = env.scenario
        before = scn.packages[0].state.pos.clone()
        flips = scn.sx.clone(), scn.sy.clone()
        env.reset_at(1)
        after = scn.packages[0].state.pos
        self.assertTrue(torch.equal(before[[0, 2]], after[[0, 2]]))
        self.assertTrue(torch.equal(flips[0][[0, 2]], scn.sx[[0, 2]]))
        self.assertTrue(inside_corridor(scn).all())
        # the reset row's walls match its own (possibly new) layout
        local = scn._local(scn.walls[0].state.pos)
        self.assertTrue(torch.allclose(local, torch.tensor(scn.walls[0].base_pos).expand_as(local), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
