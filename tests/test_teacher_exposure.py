"""Check that sham scheduling cannot change either physics or privileged inputs."""

import unittest

import torch
import vmas

from experiments.teacher_exposure.evaluate import LAYOUTS, affected_robots
from transport.maneuver_demos import healthy_demo_mask
from transport.position_teacher import BurstTransport


class ExposureTests(unittest.TestCase):
    def test_sham_schedule_keeps_all_drives_healthy_and_contact_can_trigger_labels(self):
        scenario = BurstTransport()
        env = vmas.make_env(
            scenario=scenario,
            num_envs=4,
            device="cpu",
            continuous_actions=True,
            n_agents=4,
            seed=77,
            fault_mode="balanced",
            healthy_team=True,
        )
        env.reset()
        scenario.episode_fault_mode.fill_(3)
        scenario.selected.zero_()
        scenario.selected[:, 0] = True
        scenario.onset.zero_()
        scenario.elapsed[:] = torch.tensor([0, 1, 74, 75])
        scenario.world.agents[0].set_pos(scenario.packages[0].state.pos.clone(), batch_index=None)
        scenario._update_fault()
        triggered, use = healthy_demo_mask(scenario, torch.zeros(4, dtype=torch.bool))
        self.assertEqual(triggered.tolist(), [True, True, True, False])
        self.assertEqual(use.sum(1).tolist(), [3, 3, 3, 0])
        self.assertFalse(use[:, 0].any())
        self.assertFalse(scenario.faulty.any())
        self.assertFalse(scenario.hint.any())
        for agent in env.agents:
            agent.action.u = torch.full((4, 2), 0.3)
            scenario.process_action(agent)
            self.assertTrue(agent.action.u.eq(0.3).all())
            self.assertFalse(scenario.info(agent)["fault_mode"].any())

    def test_extra_drive_is_distinct_and_repeatable(self):
        for layout in LAYOUTS:
            robots = affected_robots(layout)
            self.assertTrue((robots[:, 0] != robots[:, 1]).all())
            self.assertTrue(torch.equal(robots, affected_robots(layout)))
