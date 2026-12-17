import unittest

import torch

from experiments.handoff import learn
from experiments.handoff.approach import THRESHOLD, Tracker
from experiments.handoff.batch import Batch
from experiments.handoff.common import actor, routed
from experiments.handoff.planner import swept_safe
from experiments.handoff.policies import local
from experiments.matched.train import (
    ARMS,
    base,
    build,
    guidance,
    marks,
    optimizers,
    schedule,
    score,
    selection,
)


class MatchedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_budget_and_panels(self):
        for name in ARMS:
            tune = selection(name)
            self.assertEqual(len({r["id"] for r in tune}), 24)
            self.assertTrue(all(r["split"] == "dev" for r in tune))
            self.assertFalse({r["id"] for r in tune} & {r["id"] for r in score.panel(name)})
            rows = schedule(name, 0)
            self.assertEqual(64, len(marks(name)))
            self.assertEqual(max(marks(name)), len(rows))
            self.assertTrue(all(r["split"] == "train" for r in rows))
            for k, v in marks(name).items():
                self.assertLessEqual(abs(k * base.B[name] - v * 250000), base.B[name] / 2)
            for i in range(0, len(rows), 5):
                self.assertEqual(
                    len({(r["geometry"], r["noise"], r["seed"]) for r in rows[i : i + 4]}), 1
                )

    def test_residual_sign_bounds_and_exact_priors(self):
        for name in ARMS:
            b = Batch(schedule(name, 0)[0], 8)
            for kind in ["residual", "res_contact"] if name == "doorway" else ["residual"]:
                model = build(name, kind)
                model.reset(b)
                rule = Tracker(model.base, THRESHOLD, contact=True)
                if kind == "res_contact":
                    rule.reset(b)
                for t in (0, 10):
                    b.t = t
                    if t:
                        # Exercise the latched handoff as well as the approach.
                        b.obs[..., 6] = b.obs[..., 11]
                    prior = (
                        rule.act(b) if kind == "res_contact" else actor(routed(b.obs, name), model.base)
                    )
                    torch.testing.assert_close(model.act(b), prior, rtol=0, atol=0)
                    model.command = torch.ones_like(prior) * torch.tensor([4.0, -4.0])
                    delta = 0.5 * model.command.tanh() * local(b.obs, name)[1]
                    torch.testing.assert_close(model.drive(b), (prior + delta).clamp(-1, 1))
                    self.assertTrue((model.drive(b).abs() <= 1).all())

    def test_swept_segments(self):
        # Segment endpoints are legal, but interpolation penetrates the wall.
        a = torch.tensor([[-0.61, 0.9], [0.0, -0.5], [0.0, -0.1], [-0.5, 0.0]])
        z = torch.tensor([[0.51, -0.8], [0.0, 0.5], [0.0, 0.1], [-0.5, 0.6]])
        self.assertEqual(swept_safe(a, z, True, 0.2, 0.15).tolist(), [False, False, True, True])
        a = torch.tensor([[-0.8, 0.0], [-0.5, 0.5], [-0.1, 0.0], [-0.8, 0.0]])
        z = torch.tensor([[0.0, 0.8], [-0.5, 0.0], [-0.1, 0.9], [0.0, 0.1]])
        self.assertEqual(swept_safe(a, z, False, 0.1, 0.15).tolist(), [False, False, True, True])
        self.assertTrue(
            torch.equal(swept_safe(a, z, False, 0.1, 0.15), swept_safe(z, a, False, 0.1, 0.15))
        )

    def test_shared_goal_and_reward(self):
        for name in ARMS:
            b = Batch(schedule(name, 1)[0], 12)
            model = build(name, "mapush")
            model.reset(b)
            out = model.act(b)
            self.assertEqual(model.command.shape, (12, 1, 2))
            torch.testing.assert_close(model.path.path[:, 0], b.pkg.state.pos, atol=1e-6, rtol=0)
            x = b.obs[..., :11].clone()
            x[..., 4:6] = b.pkg.state.pos[:, None] - model.ref[:, None]
            torch.testing.assert_close(out, actor(x, model.base))
            base_reward = guidance(model, b)
            model.command = torch.ones_like(model.command)
            x[..., 4:6] -= 0.25 * model.command.tanh()
            torch.testing.assert_close(model.drive(b), actor(x, model.base))
            self.assertTrue((guidance(model, b) < base_reward).all())

    def test_ppo_logp_overrides_and_updates(self):
        for name in ARMS:
            for arm in ("residual", "mapush"):
                row = schedule(name, 2)[3]
                m = build(name, arm)
                opts = optimizers(m, arm, 1.0)
                params = [p.clone() for p in m.pi.parameters()]
                frozen = [w.clone() for pair in m.base for w in pair]
                data, _ = learn.rollout(m, row, 6, shaping=guidance if m.central else None)
                x, u, old, mask, *_ = data
                logp, _ = learn.likelihood(m, m.pi(x), u)
                torch.testing.assert_close(logp, old, rtol=1e-4, atol=1e-5)
                self.assertTrue((mask.sum(1) == (1 if m.central else base.K[name] - 1)).all())
                count, _, _ = learn.update(m, data, *opts, None, 1)
                self.assertGreater(count, 0)
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(params, m.pi.parameters())))
                self.assertTrue(
                    all(torch.equal(a, b) for a, b in zip(frozen, [w for pair in m.base for w in pair]))
                )
