"""Checks that MAPPO training on the dataset only uses train rows and fresh starting positions."""
import csv
import os
import shutil
import sys
import unittest
from unittest import mock

from experiments.database import train as dbtrain
from transport.database import read_manifest

RUN = "_test_dataset_train"


class DatasetTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        argv = ["train", "--env", "open", "--robots", "4", "--run_name", RUN,
                "--n_iters", "3", "--frames_per_round", "1200"]
        with mock.patch.object(sys, "argv", argv):
            dbtrain.main()
        cls.out = os.path.join("runs", RUN)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(os.path.join("runs", RUN), ignore_errors=True)

    def test_saves_a_testable_team(self):
        for name in ("policy.pt", "config.json", "log.csv", "missions.csv"):
            self.assertTrue(os.path.exists(os.path.join(self.out, name)), name)

    def test_uses_dataset_entropy_bonus(self):
        import json
        cfg = json.load(open(os.path.join(self.out, "config.json")))
        self.assertAlmostEqual(cfg["entropy_coef"], 3e-3)

    def test_only_train_rows_with_fresh_seeds(self):
        train_ids = {r["id"] for r in read_manifest(dbtrain.MANIFEST, split="train", env="open", robots="4")}
        with open(os.path.join(self.out, "missions.csv")) as f:
            used = list(csv.DictReader(f))
        self.assertEqual(len(used), 3)
        for r in used:
            self.assertIn(r["id"], train_ids)
            self.assertGreaterEqual(int(r["round_seed"]), dbtrain.SEED_OFFSET)


if __name__ == "__main__":
    unittest.main()
