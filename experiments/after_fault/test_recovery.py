import unittest

import numpy as np
import torch

from experiments.after_fault.benchmark import OUT, Rear, evaluate
from experiments.after_fault.forks import history, mission
from experiments.after_fault.learn import read, utility
from experiments.after_fault.report import auc, bootstrap, catchup
from experiments.database.run import summarise
from experiments.handoff.approach import THRESHOLD
from experiments.handoff.batch import Batch
from experiments.handoff.common import weights
from experiments.handoff.report import summarize
from experiments.passage.measure import policy


class RecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_juliette_trigger_convention(self):
        h, _ = mission("eval", 0, "healthy")
        f, _ = mission("eval", 0, "adversarial")
        f.update(faults="frozen|closest|door_near|perm;adversarial|closest|door_straddle|perm")

        def eps(success, trig=None):
            rows = []
            for i, yes in enumerate(success):
                row = {
                    "delivered": yes,
                    "steps_to_delivery": 190 if yes else "",
                    "who": "test",
                    "through_door": 1,
                }
                if trig is not None:
                    for k, t in enumerate(trig[i], 1):
                        row[f"fault{k}_started"] = int(t >= 0)
                        row[f"fault{k}_step"] = t if t >= 0 else ""
                rows.append(row)
            return rows

        triggers = [[10, 50], [10, -1], [10, 50], [-1, -1]]
        paired = summarise([(h, eps([1, 1, 1, 1])), (f, eps([0, 0, 1, 0], triggers))])[1]
        rec = {
            "arm": "rear",
            "model": "test",
            "seed": -1,
            "initial": "test",
            "episodes": 4,
            "finish": [0, 0, 190, 0],
            "delivered": 1,
            "cross": [50, 0, 50, 0],
            "crossed": 2,
            "triggers": list(zip(*triggers, strict=True)),
        }
        ours = summarize(f, rec, {"initial": "test", "finish": [190] * 4})
        self.assertEqual(paired["episodes_fault_started"], ours["started"])
        self.assertEqual(paired["fault_cost_started"] * 100, ours["cost_pp"])
        self.assertEqual(ours["started"], 2)

    def test_catchup_ten_consecutive_or_delivery(self):
        h = {"trajectory": np.ones((5, 61))}
        v = {"trajectory": np.full((5, 61), 1.1), "finish": np.array([0, 0, 0, 170, 171])}
        v["trajectory"][0, 1:11] = 1
        v["trajectory"][1, :10] = 1
        v["trajectory"][2, 1:20:2] = 1
        np.testing.assert_array_equal(catchup(v, h), [True, False, False, True, False])

    def test_utility_counts_failures_and_drive(self):
        d = {
            "finish": np.array([0, 300, 280]),
            "postwall": np.array([0, 0, 10]),
            "postdrive": np.array([0, 0, 50]),
        }
        np.testing.assert_allclose(utility(d), [-0.3, 0.7, 0.7])

    def test_inputs_are_local(self):
        x = torch.randn(6, 3, 8, 13)
        release = torch.zeros(3, 8)
        before = history(list(x), release)
        x[:, :, 1:] = torch.randn_like(x[:, :, 1:])
        release[:, 1:] = 1
        after = history(list(x), release)
        self.assertEqual(before.shape, (3, 8, 37))
        torch.testing.assert_close(before[:, 0], after[:, 0])

    def test_published_rear_equivalence(self):
        row, _ = mission("eval", 1, "adversarial")
        b = Batch(row, 16)
        model = Rear(weights("baseline"), THRESHOLD, contact=True)
        model.reset(b)
        old, _ = policy(b, 0, "rear")
        for _ in range(160):
            u = model.act(b)
            torch.testing.assert_close(u, old(b), rtol=0, atol=0)
            b.step(u)

    @unittest.skipUnless(
        (OUT / "selectors.pt").exists()
        and ((OUT / "forks.zip").exists() or (OUT / "eval/00_adversarial_value.npz").exists()),
        "Needs the trained selector and the paired evaluation records",
    )
    def test_frozen_selector_reproduces_fork(self):
        row, _ = mission("eval", 0, "adversarial")
        rec = evaluate(row, "value")
        saved = read("eval", 0, "adversarial", "value")
        np.testing.assert_array_equal(rec["finish"], saved["finish"])
        self.assertEqual(rec["initial"], saved["initial"])

    def test_paired_resampling(self):
        v = np.array([[1, 0], [1, 1]])
        eligible = np.array([[True, False], [True, True]])
        stats = bootstrap(v, eligible, np.array([[0, 0], [1, 0], [1, 1]]))
        self.assertEqual(stats["low"], 1)
        self.assertEqual(stats["high"], 1)
        self.assertEqual(auc(np.array([0, 1]), np.array([1, 0])), 0.5)
