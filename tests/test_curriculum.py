import unittest
import torch
import vmas

from transport.position_teacher import BurstTransport


class CurriculumTests(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        self.scenario = BurstTransport()
        self.env = vmas.make_env(
            scenario=self.scenario,
            num_envs=1000,
            device="cpu",
            continuous_actions=True,
            n_agents=4,
            fault_mode="balanced",
            episode_fault_prob=0.0,
        )

    def test_zero_probability(self):
        self.scenario.episode_fault_prob = 0.0
        self.env.reset()
        self.assertFalse(self.scenario.selected.any().item())

    def test_full_probability(self):
        self.scenario.episode_fault_prob = 1.0
        self.env.reset()
        counts = self.scenario.selected.sum(dim=1)
        self.assertTrue((counts == 1).all().item())

    def test_curriculum_probabilities(self):
        for probability in (0.25, 0.375, 0.50, 0.75):
            self.scenario.episode_fault_prob = probability
            self.env.reset()

            observed = (
                self.scenario.selected.any(dim=1)
                .float().mean().item()
            )

            print(
                f"Expected: {probability:.3f} | "
                f"Observed: {observed:.3f}"
            )

            self.assertAlmostEqual(
                observed, probability, delta=0.06
            )

    def test_balanced_fault_types(self):
        self.scenario.episode_fault_prob = 1.0
        self.env.reset()

        modes = self.scenario.episode_fault_mode

        for mode in (1, 2, 3):
            fraction = (modes == mode).float().mean().item()
            self.assertAlmostEqual(
                fraction, 1 / 3, delta=0.06
            )

    def test_legacy_balanced_sampling(self):
        self.scenario.episode_fault_prob = None
        self.env.reset()

        observed = (
            self.scenario.selected.any(dim=1)
            .float().mean().item()
        )

        self.assertAlmostEqual(observed, 0.75, delta=0.06)


if __name__ == "__main__":
    unittest.main()
