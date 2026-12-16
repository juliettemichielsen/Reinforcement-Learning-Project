"""Replay stock TorchRL actions and verify the fast trainer's public outputs."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.database import run, train
from experiments.database.fast import collect


class Replay:
    def __init__(self, batch):
        self.samples = iter(
            zip(batch["agents", "action"].unbind(1), batch["agents", "action_log_prob"].unbind(1))
        )

    def get_dist(self, inputs):
        return self

    def rsample_and_log_prob(self):
        return next(self.samples)


class FastTrainingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(23)

    def test_fast_rejects_open_floor(self):
        with (
            patch.object(
                sys,
                "argv",
                ["train", "--fast", "--env", "open", "--robots", "4", "--run_name", "_open"],
            ),
            self.assertRaises(SystemExit),
        ):
            train.get_args()

    def test_noisy_rollouts_match_through_resets(self):
        for name, robots in [("doorway", 8), ("corner", 4), ("doorway", 4), ("corner", 8)]:
            with (
                self.subTest(env=name),
                patch.object(
                    sys,
                    "argv",
                    [
                        "train",
                        "--env",
                        name,
                        "--robots",
                        str(robots),
                        "--run_name",
                        "_replay",
                        "--frames_per_round",
                        "6000",
                    ],
                ),
            ):
                b = train.base_args(train.get_args())
                rows = train.read_manifest(train.MANIFEST, env=name, robots=robots, split="dev")
                row = next(
                    r
                    for r in rows
                    if r["faults"].startswith("random|closest|step:0") and "a0.10" in r["id"]
                )
                env = train.build(row, b, int(row["seed"]), "cpu")
                policy = train.base.make_policy(env, b, "cpu")
                train.base.load_actor(policy, b.init_actor, "cpu", pad=True)
                collector = train.SyncDataCollector(
                    env,
                    policy,
                    device="cpu",
                    frames_per_batch=b.frames_per_batch,
                    total_frames=b.frames_per_batch,
                )
                try:
                    stock = next(iter(collector))
                finally:
                    collector.shutdown()
                    env.close()
                if (name, robots) in (("doorway", 8), ("corner", 4)):
                    self.assertTrue(stock["next", "agents", "info", "success"][:, :-1].any())
                fast = collect(row, b.num_envs, Replay(stock))
                for key in [
                    ("agents", "observation"),
                    ("agents", "info", "faulty"),
                    ("next", "agents", "observation"),
                    ("next", "agents", "reward"),
                    ("next", "agents", "episode_reward"),
                    ("next", "agents", "info", "success"),
                    ("next", "done"),
                    ("next", "terminated"),
                ]:
                    torch.testing.assert_close(fast[key], stock[key], atol=0, rtol=0, msg=str(key))

    def test_trains_a_team_that_the_stock_runner_can_score(self):
        with (
            tempfile.TemporaryDirectory() as out,
            patch.object(
                sys,
                "argv",
                [
                    "train",
                    "--env",
                    "doorway",
                    "--robots",
                    "8",
                    "--fast",
                    "--n_iters",
                    "1",
                    "--frames_per_round",
                    "1200",
                    "--run_name",
                    out,
                ],
            ),
        ):
            train.main()
            with (Path(out) / "log.csv").open() as f:
                log = next(csv.DictReader(f))
            self.assertEqual(int(log["updates"]), 20)
            self.assertEqual(int(log["frames"]), 1200)
            train_ids = {r["id"] for r in train.read_manifest(train.MANIFEST, split="train")}
            self.assertIn(log["mission"], train_ids)
            row = train.read_manifest(train.MANIFEST, env="doorway", robots=8, split="test")[0]
            self.assertEqual(len(run.run_row(row, out, 2, cfg=run.load_config(out))), 2)
