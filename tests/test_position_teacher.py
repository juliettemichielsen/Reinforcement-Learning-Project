"""Regression checks for the position signal, timing, and nominal initialization."""
import unittest
from argparse import Namespace
from pathlib import Path

import torch
import vmas
from tensordict.nn import InteractionType, set_interaction_type

from transport.actor_memory import initialize_from_nominal
from transport.teacher_rollout import evaluate
from transport.position_teacher import BURST_LENGTH, HINT_KEY, HINT_WIDTH, BurstTransport, team_hint
from transport.train import make_env, make_policy


class PositionTeacherTests(unittest.TestCase):
    def test_burst_boundaries_and_partial_reset(self):
        env = vmas.make_env(scenario=BurstTransport(), num_envs=3, device="cpu",
                            continuous_actions=True, seed=72, n_agents=4, fault_mode="balanced")
        env.reset()
        scenario = env.scenario
        scenario.selected[:] = False
        scenario.selected[:2, 0] = True
        scenario.episode_fault_mode[:] = torch.tensor([1, 3, 0])
        scenario.onset[:] = torch.tensor([0, BURST_LENGTH, 0])
        scenario.elapsed[:] = 0
        scenario._update_fault()
        actions = [torch.zeros(3, 2) for _ in env.agents]
        for step in range(2 * BURST_LENGTH + 1):
            early = step < BURST_LENGTH
            late = BURST_LENGTH <= step < 2 * BURST_LENGTH
            expected = torch.tensor([early, late, False])
            self.assertTrue(torch.equal(scenario.faulty[:, 0], expected))
            self.assertTrue(torch.equal(scenario.hint[:, 3].abs(), expected.float()))
            self.assertTrue(torch.equal(scenario.hint[:, 0].bool(), torch.tensor([early, False, False])))
            self.assertTrue(torch.equal(scenario.hint[:, 2].bool(), torch.tensor([False, late, False])))
            _, _, _, info = env.step([a.clone() for a in actions])
            self.assertTrue(torch.equal(info[0]["faulty"].bool(), scenario.faulty[:, 0]))
            self.assertTrue(torch.equal(info[2]["team_hint"], scenario.hint))
        elapsed = scenario.elapsed.clone()
        env.reset_at(1)
        self.assertEqual(scenario.elapsed.tolist(), [elapsed[0].item(), 0, elapsed[2].item()])

    def test_side_moves_with_robot_and_follows_goal_axis(self):
        env = vmas.make_env(scenario=BurstTransport(), num_envs=1, device="cpu",
                            continuous_actions=True, seed=31, n_agents=4, fault_mode="balanced")
        env.reset()
        scenario = env.scenario
        scenario.faulty.zero_()
        scenario.faulty[:, 2] = True
        scenario.episode_fault_mode.fill_(3)
        crate = scenario.packages[0]
        crate.state.pos.zero_()
        crate.goal.state.pos[:] = torch.tensor([0., 1.])
        for y, expected in [(-0.2, -1), (0.0, 1), (0.2, 1)]:
            env.agents[2].state.pos[:] = torch.tensor([0.5, y])
            self.assertEqual(team_hint(scenario).tolist(), [[0., 0., 1., expected]])
        scenario.faulty.zero_()
        self.assertEqual(team_hint(scenario).tolist(), [[0., 0., 0., 0.]])

    def test_evaluation_uses_the_pre_action_side_and_masks_only_side(self):
        config = Namespace(n_agents=4, fault_hint="type_side")
        saved = []
        for hide_side in (False, True):
            hints = []

            def record(td):
                hint = td[HINT_KEY]
                torch.testing.assert_close(hint, hint[:, :1].expand_as(hint))
                hints.append(hint[:, 0].clone())
                td.set(("agents", "action"), torch.zeros(3, 4, 2))
                return td

            result = evaluate(record, config, 3, 57, "adversarial", 2, 6, "cpu",
                              fault_steps=2, hide_side=hide_side)
            saved.append((result, torch.stack(hints)))
        (result, visible), (masked_result, hidden) = saved
        self.assertEqual(result, masked_result)
        torch.testing.assert_close(visible[..., :3], hidden[..., :3])
        self.assertEqual(hidden[..., 3].count_nonzero().item(), 0)
        expected_active = torch.tensor([0., 0., 1., 1., 0., 0.])[:, None].expand(-1, 3)
        torch.testing.assert_close(visible[..., 2], expected_active)
        torch.testing.assert_close(visible[..., 3].abs(), expected_active)

    def test_contact_hint_timing_and_input_projection(self):
        from transport.position_teacher import CONTACT_HINT, active_contact, physical_hint

        args = Namespace(n_agents=4, fault_mode="balanced", obs_faults=False, p_fault=.25,
                         max_steps=300, seed=201, actor_memory="off", hidden=256, fault_hint=CONTACT_HINT)
        env = make_env(args, 3, "cpu")
        self.addCleanup(env.close)
        td = env.reset()
        actor = make_policy(env, args, "cpu")
        nominal = make_policy(env, args, "cpu", nominal=True)
        initialize_from_nominal(actor, nominal, Path(__file__).resolve().parents[1] / "runs/baseline/policy.pt",
                                extra_inputs=HINT_WIDTH)
        td[HINT_KEY][..., 4:] = 1.
        with set_interaction_type(InteractionType.DETERMINISTIC), torch.no_grad():
            torch.testing.assert_close(actor(td.clone())["agents", "action"],
                                       nominal(td.clone())["agents", "action"], atol=1e-6, rtol=1e-6)
        scenario = env.base_env._env.scenario
        scenario.selected[:] = False
        scenario.selected[:, 1] = True
        scenario.episode_fault_mode[:] = 3
        scenario.onset[:] = torch.tensor([0, 1, 0])
        scenario.elapsed[:] = 0
        agent = scenario.world.agents[1]
        agent.state.pos.copy_(scenario.packages[0].state.pos)
        scenario._update_fault()
        self.assertEqual(active_contact(scenario).tolist(), [True, False, True])
        self.assertEqual(scenario.hint[:, -1].tolist(), [0., 0., 0.])
        scenario.pre_step()
        agent.state.pos[:, 0] += 1.
        scenario.post_step()
        self.assertEqual(scenario.hint[:, -2:].tolist(), [[1., 1.], [1., 0.], [1., 1.]])
        scenario.reset_world_at(2)
        self.assertEqual(scenario.previous_contact.tolist(), [True, False, False])

        saved = []
        for hidden in (False, True):
            hints = []
            expected = []
            last_contact = torch.zeros(3, dtype=torch.bool)

            def inspect(step, env, victims):
                nonlocal last_contact
                expected.append(physical_hint(env.scenario, last_contact))
                last_contact = active_contact(env.scenario)

            def record(td):
                hints.append(td[HINT_KEY][:, 0].clone())
                td["agents", "action"] = torch.zeros(3, 4, 2)
                return td

            evaluate(record, args, 3, 54, "adversarial", 1, 60, "cpu", fault_steps=55,
                     before_action=inspect, hide_physical=hidden)
            physical = torch.stack(expected)
            self.assertTrue(physical[..., 1].any().item())
            hints = torch.stack(hints)
            torch.testing.assert_close(hints[..., 4:], torch.zeros_like(physical) if hidden else physical)
            saved.append(hints[..., :4])
        torch.testing.assert_close(*saved)

    def test_nominal_actions_and_control_mask(self):
        args = Namespace(n_agents=4, fault_mode="balanced", obs_faults=False, p_fault=.25,
                         max_steps=300, seed=201, actor_memory="off", hidden=256, fault_hint="type")
        env = make_env(args, 4, "cpu")
        self.addCleanup(env.close)
        nominal = make_policy(env, args, "cpu", nominal=True)
        control = make_policy(env, args, "cpu")
        checkpoint = Path(__file__).resolve().parents[1] / "runs/baseline/policy.pt"
        initialize_from_nominal(control, nominal, checkpoint, extra_inputs=HINT_WIDTH)
        td = env.reset()
        with set_interaction_type(InteractionType.DETERMINISTIC), torch.no_grad():
            original = nominal(td.clone())["agents", "action"]
            hinted = control(td.clone())["agents", "action"]
            torch.testing.assert_close(original, hinted, rtol=1e-6, atol=1e-6)
            # Test the control mask with nonzero side weights as well.
            first = next(m for m in control.modules() if isinstance(m, torch.nn.Linear))
            first.weight[:, -1].fill_(1.)
            for value in (-1., 1.):
                td[HINT_KEY][..., -1] = value
                torch.testing.assert_close(control(td.clone())["agents", "action"], hinted)


if __name__ == "__main__":
    unittest.main()
