"""Checks for the scenario database: row format, splits, fault timing, robot choice, noise."""
import unittest

import torch

from experiments.database.generate import DEFAULT_GRID, generate
from experiments.scenarios.corner_check import corner_aim
from experiments.scenarios.doorway_check import push_towards
from transport.corner import make_corner_env
from transport.database import make_env, make_id, make_row, parse_faults, parse_geometry, parse_noise


def corner_row(faults="healthy", noise=(0.0, 0.0), seed=4, robots=4, mirror=0):
    return make_row("corner", dict(width=0.7, exit_width=0.7, crate_length=0.3, mirror=mirror),
                    robots, parse_faults(faults), noise[0], noise[1], seed, "test")


def run_push(env, steps):
    scn = env.scenario
    for _ in range(steps):
        env.step([push_towards(a, scn.packages[0], corner_aim(scn)) for a in env.agents])
    return scn


class RowFormatTests(unittest.TestCase):
    def test_row_round_trip(self):
        row = corner_row("frozen|closest|turn_mid|perm;adversarial|2|step:100|75", (0.1, 0.02))
        self.assertEqual(row["faults"], "frozen|closest|turn_mid|perm;adversarial|2|step:100|75")
        geom = parse_geometry("corner", row["geometry"])
        again = make_id("corner", geom, row["robots"], parse_faults(row["faults"]),
                        parse_noise(row["noise"]), row["seed"])
        self.assertEqual(again, row["id"])

    def test_bad_rows_are_refused(self):
        with self.assertRaises(ValueError):
            parse_faults("melted|closest|turn_mid|perm")
        with self.assertRaises(ValueError):  # a doorway moment in the corner
            make_env(corner_row("frozen|closest|door_entry|perm"), num_envs=1)
        with self.assertRaises(ValueError):  # robot 5 in a team of 4
            make_env(corner_row("frozen|5|step:0|perm"), num_envs=1)


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate(DEFAULT_GRID)

    def test_ids_are_unique(self):
        self.assertEqual(len({r["id"] for r in self.rows}), len(self.rows))

    def test_seed_decides_split(self):
        seeds = {s: name for name, ss in DEFAULT_GRID["seeds"].items() for s in ss}
        for r in self.rows:
            want = seeds[r["seed"]]
            if r["split"] in ("heldout", "excluded"):
                self.assertEqual(r["split"], "heldout" if want == "test" else "excluded")
            else:
                self.assertEqual(r["split"], want)

    def test_every_env_has_every_split(self):
        for env in ("open", "doorway", "corner"):
            splits = {r["split"] for r in self.rows if r["env"] == env}
            self.assertTrue({"train", "dev", "test"} <= splits, env)

    def test_heldout_combinations_never_trained(self):
        # e.g. tight doorway + nearest pusher fails just before the door: only heldout/excluded
        for r in self.rows:
            if "frozen|closest|door_near" in r["faults"] and "door_width=0.45" in r["geometry"]:
                self.assertIn(r["split"], ("heldout", "excluded"))
        # ...while its parts are trained on elsewhere
        trained = [r for r in self.rows if r["split"] == "train"]
        self.assertTrue(any("door_near" in r["faults"] for r in trained))
        self.assertTrue(any("door_width=0.45" in r["geometry"] for r in trained))

    def test_unsolvable_layout_is_gone(self):
        # corner, crate 0.5, exit 0.45: no team ever delivered, so it was removed
        self.assertFalse(any("exit_width=0.45;crate_length=0.50" in r["geometry"] for r in self.rows))


class FaultTimingTests(unittest.TestCase):
    def test_healthy_row_matches_plain_corner(self):
        a = make_env(corner_row(), num_envs=8); a.reset()
        sa = run_push(a, 60)
        b = make_corner_env("corner_w0.70_e0.70_l0.30_m0_s4", num_envs=8, torchrl=False); b.reset()
        sb = run_push(b, 60)
        self.assertTrue(torch.allclose(sa.packages[0].state.pos, sb.packages[0].state.pos))

    def test_step_fault_starts_and_ends_on_time(self):
        env = make_env(corner_row("frozen|2|step:30|20"), num_envs=4); env.reset()
        scn = env.scenario
        for t in range(60):
            env.step([push_towards(a, scn.packages[0], corner_aim(scn)) for a in env.agents])
            broken = scn.faulty[:, 2].all().item()
            self.assertEqual(broken, 30 <= t < 50, f"step {t}")
            self.assertEqual(scn.faulty.sum(1).max().item(), 1 if 30 <= t < 50 else 0)
        self.assertTrue((scn.trigger_step[:, 0] == 30).all())

    def test_frozen_and_partial_commands(self):
        env = make_env(corner_row("frozen|0|step:0|perm;partial|1|step:0|perm"), num_envs=4); env.reset()
        full = [torch.ones(4, 2) for _ in env.agents]
        env.step(full)
        u = [a.action.u for a in env.agents]
        self.assertTrue(torch.all(u[0] == 0))
        self.assertTrue(torch.allclose(u[1], u[2] * 0.5))

    def test_closest_and_farthest_robot(self):
        env = make_env(corner_row("frozen|closest|step:5|perm;random|farthest|step:5|perm"), num_envs=6); env.reset()
        scn = env.scenario
        for _ in range(5):
            env.step([torch.zeros(6, 2) for _ in env.agents])
        pos = torch.stack([a.state.pos for a in env.agents], 1)
        d = (pos - scn.packages[0].state.pos[:, None]).norm(dim=-1)
        env.step([torch.zeros(6, 2) for _ in env.agents])
        self.assertTrue(torch.equal(scn.fault_robot[:, 0], d.argmin(1)))
        self.assertTrue(torch.equal(scn.fault_robot[:, 1], d.argmax(1)))

    def test_moments_happen_in_order(self):
        rows = corner_row("frozen|farthest|turn_entry|perm;frozen|farthest|turn_mid|perm", robots=8)
        env = make_env(rows, num_envs=20); env.reset()
        scn = run_push(env, 500)
        both = (scn.trigger_step >= 0).all(1)
        self.assertGreater(both.float().mean().item(), 0.5)
        self.assertTrue((scn.trigger_step[both, 0] < scn.trigger_step[both, 1]).all())

    def test_faulted_row_starts_like_its_healthy_twin(self):
        starts = []
        for faults in ("healthy", "random|closest|step:0|perm;adversarial|farthest|contact|perm"):
            env = make_env(corner_row(faults, noise=(0.1, 0.02)), num_envs=4); env.reset()
            starts.append(torch.stack([e.state.pos for e in env.scenario.world.agents + env.scenario.packages]))
        self.assertTrue(torch.equal(starts[0], starts[1]))

    def test_noise(self):
        quiet = make_env(corner_row(), num_envs=4); o1 = quiet.reset()
        noisy = make_env(corner_row(noise=(0.1, 0.05)), num_envs=4); o2 = noisy.reset()
        # same seed, so same starting positions; only the observations differ
        self.assertTrue(torch.allclose(quiet.scenario.packages[0].state.pos, noisy.scenario.packages[0].state.pos))
        self.assertFalse(torch.allclose(o1[0], o2[0]))
        self.assertLess((o1[0] - o2[0]).abs().mean().item(), 0.2)


if __name__ == "__main__":
    unittest.main()
