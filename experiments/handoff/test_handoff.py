"""Checks for deployment inputs, paired starts, scoring and the training objective."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.batch import Batch
from experiments.handoff.common import actor, script
from experiments.handoff.demos import save, schedule
from experiments.handoff.learn import likelihood, rollout, update
from experiments.handoff.policies import Controller, guided, restore
from experiments.handoff.report import aggregate, compare, summarize
from experiments.scenarios.corner_check import corner_aim
from experiments.scenarios.doorway_check import door_aim, push_towards


class HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_train_only(self):
        for env in ("doorway", "corner"):
            for seed in range(5):
                rows = schedule(env, seed, 50)
                self.assertEqual(len(rows), 50)
                self.assertTrue(all(r["split"] == "train" and int(r["seed"]) >= 10000000 for r in rows))
                for offset in range(0, 50, 5):
                    h, f, r = rows[offset : offset + 3]
                    for key in ("geometry", "noise", "seed"):
                        self.assertEqual(h[key], f[key])
                        self.assertEqual(h[key], r[key])
                    self.assertEqual(
                        [a["faults"].split("|")[0] for a in (h, f, r)], ["healthy", "frozen", "random"]
                    )

    def test_pairs_and_script(self):
        for name in ("doorway", "corner"):
            b, c, d = [Batch(row, 8) for row in schedule(name, 2, 3)]
            self.assertEqual(b.hash, c.hash)
            self.assertEqual(c.hash, d.hash)
            self.assertTrue(torch.equal(b.obs, c.obs))
            for _ in range(12):
                aim = (door_aim if name == "doorway" else corner_aim)(b.scn)
                expected = torch.stack([push_towards(a, b.pkg, aim) for a in b.robots], 1)
                self.assertTrue(torch.equal(script(b), expected))
                b.step(expected)

    def test_local_execution(self):
        # No access to simulator state, task width, teammate, reward, clock beyond stride or fault labels.
        for name, k in [("doorway", 8), ("corner", 4)]:
            b = SimpleNamespace(
                obs=torch.randn(5, k, 13),
                n=5,
                k=k,
                t=0,
                name=name,
                stopped=torch.zeros(5, dtype=torch.bool),
            )
            for arm in (
                "ours",
                "adaptive",
                "dagger",
                "residual",
                "track",
                "contact",
                "distill",
                "near",
            ):
                if arm in ("track", "contact", "distill", "near") and name == "corner":
                    continue
                m = Controller(name, arm)
                if arm in ("track", "near"):
                    m = Tracker(m.base, THRESHOLD, contact=arm == "near")
                else:
                    torch.nn.init.normal_(m.pi[-1].weight)
                m.reset(b)
                out = m.act(b)[:, 0]
                b.obs[:, 1:] = torch.randn_like(b.obs[:, 1:])
                m.reset(b)
                torch.testing.assert_close(out, m.act(b)[:, 0], rtol=0, atol=0)
                self.assertTrue((out.abs() <= 1).all())

    def test_handoff_stays_released(self):
        for arm in ("ours", "adaptive", "contact"):
            m = Controller("doorway", arm)
            b = Batch(schedule("doorway", 0, 1)[0], 4)
            m.reset(b)
            m.pi[-1].bias.data[2] = 1
            m.act(b)
            m.pi[-1].bias.data[2] = -1
            b.t = 10
            action = m.act(b)
            nominal = b.obs[..., :11]
            self.assertTrue(
                torch.equal(guided(b.obs, m.name, m.command[..., :2], m.release > 0), nominal)
            )
            # The guided actor edits a contiguous copy. BLAS can round a strided view differently.
            expected = actor(nominal.contiguous() if arm == "ours" else nominal, m.base)
            self.assertTrue(torch.equal(action, expected))
            self.assertTrue((m.release == 1).all())
            m.reset(b)
            self.assertTrue((m.release == 0).all())

    def test_released_ignores_continuous_logprob(self):
        m = Controller("doorway", "ours")
        out = torch.randn(6, 3)
        u = torch.randn(6, 3)
        u[:, 2] = 1
        p, _ = likelihood(m, out, u)
        u[:, :2] += 1
        self.assertTrue(torch.equal(p, likelihood(m, out, u)[0]))
        torch.testing.assert_close(p, torch.nn.functional.logsigmoid(out[:, 2]))

    def test_train_and_checkpoint(self):
        for name in ("doorway", "corner"):
            for arm in ("adaptive", "ours", "mapush", "residual", "contact"):
                if arm == "contact" and name == "corner":
                    continue
                m = Controller(name, arm)
                initial = [w.clone() for pair in m.base for w in pair]
                before = m.pi[-1].weight.detach().clone()
                data, _ = rollout(m, schedule(name, 1, 1)[0], 8)
                opt = torch.optim.Adam([*m.pi.parameters(), m.logstd], lr=1e-4)
                updates = update(m, data, opt, torch.optim.Adam(m.v.parameters()), None, 1)
                self.assertGreater(updates[0], 0)
                self.assertFalse(torch.equal(m.pi[-1].weight, before))
                self.assertTrue(
                    all(
                        torch.equal(a, b) for a, b in zip(initial, [w for pair in m.base for w in pair])
                    )
                )
                with TemporaryDirectory() as folder:
                    path = Path(folder) / "model.pt"
                    save(m, 1, 8, path)
                    saved = restore(path, name, arm)
                    b = Batch(schedule(name, 2, 1)[0], 8)
                    m.reset(b)
                    saved.reset(b)
                    self.assertTrue(torch.equal(saved.act(b), m.act(b)))

    def test_exact_fault_population(self):
        r = {
            "id": "x",
            "env": "doorway",
            "split": "test",
            "faults": "a;b",
            "seed": 4,
            "noise": "",
            "geometry": "",
        }
        d = {
            "initial": "A",
            "arm": "x",
            "seed": 2,
            "model": "sha",
            "finish": [0, 0, 200, 0],
            "cross": [1, 0, 1, 2],
            "triggers": [[1, 1, 1, 1], [2, -1, 10, 3]],
            "episodes": 4,
            "delivered": 1,
            "crossed": 3,
        }
        s = summarize(r, d, {"initial": "A", "finish": [100, 100, 0, 100]})
        self.assertEqual((s["started"], s["lost"], s["rescued"]), (3, 2, 1))
        self.assertAlmostEqual(s["cost_pp"], 100 / 3)
        a = aggregate([s])
        self.assertEqual((a["no_entry_fail"], a["after_entry_fail"]), (25.0, 50.0))
        self.assertEqual(a["trigger_coverage"], 75.0)

    def test_seed_interval_uses_seed_deltas(self):
        def make(v):
            return {
                "delivery": v,
                "cost_pp": None,
                "entry": v,
                "no_entry_fail": 100 - v,
                "after_entry_fail": 0,
            }

        _, diff = compare(
            {
                ("corner", "test", "all", "ours"): {i: make(50 + i) for i in range(5)},
                ("corner", "test", "all", "plain"): {i: make(47 + i) for i in range(5)},
            }
        )
        self.assertEqual((diff[0]["lo95"], diff[0]["hi95"]), (3.0, 3.0))


if __name__ == "__main__":
    unittest.main()
