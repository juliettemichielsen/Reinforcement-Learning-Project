"""Tests for controlled dataset curriculum scheduling."""

import unittest
from collections import Counter

from experiments.dataset_curriculum.schedule import mission_schedule


class TestDatasetCurriculum(unittest.TestCase):

    def setUp(self):
        self.rows = [
            {
                "id": f"healthy_{i}",
                "faults": "healthy",
                "split": "train",
            }
            for i in range(10)
        ] + [
            {
                "id": f"faulty_{i}",
                "faults": "frozen",
                "split": "train",
            }
            for i in range(30)
        ]

    def schedule(self, arm, seed=201):
        return mission_schedule(self.rows, arm, 200, seed)

    @staticmethod
    def faulty_count(rows):
        return sum(r["faults"] != "healthy" for r in rows)

    def test_forward_schedule(self):
        rows = self.schedule("forward")
        counts = [
            self.faulty_count(rows[i:i + 50])
            for i in range(0, 200, 50)
        ]
        self.assertEqual(counts, [0, 12, 25, 38])

    def test_reverse_schedule(self):
        rows = self.schedule("reverse")
        counts = [
            self.faulty_count(rows[i:i + 50])
            for i in range(0, 200, 50)
        ]
        self.assertEqual(counts, [38, 25, 12, 0])

    def test_matched_exposure(self):
        for arm in ("forward", "reverse", "matched"):
            self.assertEqual(
                self.faulty_count(self.schedule(arm)), 75
            )

    def test_identical_mission_multisets(self):
        counts = [
            Counter(r["id"] for r in self.schedule(arm))
            for arm in ("forward", "reverse", "matched")
        ]
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(counts[0], counts[2])

    def test_reproducibility(self):
        for arm in ("forward", "reverse", "matched", "natural"):
            self.assertEqual(
                self.schedule(arm), self.schedule(arm)
            )

    def test_different_seeds(self):
        self.assertNotEqual(
            self.schedule("forward", 201),
            self.schedule("forward", 202),
        )

    def test_healthy_control(self):
        self.assertEqual(
            self.faulty_count(self.schedule("healthy")), 0
        )

    def test_standard_control(self):
        self.assertEqual(
            self.faulty_count(self.schedule("standard")), 150
        )

    def test_natural_schedule_length(self):
        self.assertEqual(len(self.schedule("natural")), 200)

    def test_reject_nontraining_missions(self):
        rows = self.rows + [
            {
                "id": "test_mission",
                "faults": "healthy",
                "split": "test",
            }
        ]
        with self.assertRaises(ValueError):
            mission_schedule(rows, "forward", 200, 201)

    def test_invalid_round_count(self):
        with self.assertRaises(ValueError):
            mission_schedule(self.rows, "forward", 199, 201)

    def test_invalid_arm(self):
        with self.assertRaises(ValueError):
            mission_schedule(self.rows, "invalid", 200, 201)


if __name__ == "__main__":
    unittest.main()
