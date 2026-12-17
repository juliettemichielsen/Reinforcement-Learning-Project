"""Run from the benchmark directory with python -m unittest experiments.extension.test_extension."""

import json
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from experiments.extension import (
    budget,
    corner_transfer,
    evidence,
    forks,
    plateau,
    pushers,
    queue,
    recognition,
    report,
    supervision,
    verify,
)
from experiments.extension import continue_fit as fit
from experiments.handoff import learn
from experiments.longrun.recovery import OPP
from experiments.matched import train


class Plan(unittest.TestCase):
    def test_contact_comparison_pairs_the_same_pushers(self):
        rows = []
        for (split, group), missions in verify.DOORWAY_PANELS.items():
            for i, seed in enumerate(pushers.SEEDS):
                hits = (20 + i * 10) * missions
                rows.append(
                    {
                        "pusher": seed,
                        "split": split,
                        "group": group,
                        "attempts": 100 * missions,
                        "res_contact": hits + 2 * missions,
                        "plain": hits,
                        "contact": hits,
                        "rear": hits,
                    }
                )
        comparison = next(verify.contact_differences(rows))
        self.assertEqual(comparison["wins"], 5)
        for key in ("mean_pp", "ci95_lo", "ci95_hi"):
            self.assertEqual(comparison[key], 2)
        rows[0]["pusher"] = rows[1]["pusher"]
        with self.assertRaises(AssertionError):
            list(verify.contact_differences(rows))

    def test_paired_corner_outcomes(self):
        row = next(
            r
            for r in queue.rows("corner", 8, "paired")
            if r["split"] == "test" and r["faults"] == OPP
        )
        residual = {"finish": [1, 0, 2, 0, 0], "triggers": [[0] * 5], "victim": [[1] * 5]}
        handoff = dict(residual, finish=[1, 3, 0, 0, 4])

        def compare():
            return list(
                corner_transfer.paired_counts(0, [row], {row["id"]: residual}, {row["id"]: handoff})
            )

        pairs = compare()
        self.assertEqual({p["group"] for p in pairs}, {"all", "faulted", "opposing start"})
        for p in pairs:
            self.assertEqual(
                (p["both"], p["handoff_only"], p["residual_only"], p["neither"]), (1, 2, 1, 1)
            )
            self.assertEqual(p["handoff_minus_residual_pp"], 20)
        handoff["victim"] = [[2] * 5]
        with self.assertRaises(AssertionError):
            compare()

    def test_noop_outcome_integrity(self):
        out = np.tile([0.0, 38.0, 1402.21887207], (2, 4, 1))
        selected = np.zeros((2, 8), dtype=bool)
        selected[1, 0] = True
        out[1, 1] = [200.0, 5.0, 650.0]
        out[0, 1, 2] = 1402.1583252
        original = out.copy()
        forks.check_noop(out, selected)
        np.testing.assert_array_equal(out, original)
        forks.check_noop(out, ~np.zeros_like(selected))
        for col, value in [(0, 1), (1, 39), (2, 1401.0), (2, np.nan), (2, np.inf)]:
            bad = out.copy()
            bad[0, 1, col] = value
            with self.assertRaises(AssertionError):
                forks.check_noop(bad, selected)

    def test_continuation_stream_and_panels(self):
        for seed in range(5):
            stream = fit.schedule("doorway", seed, 176)
            for j in (96, 112, 128, 144, 160):
                self.assertEqual(
                    stream[: max(fit.marks("doorway", j))], fit.schedule("doorway", seed, j)
                )
        panel = queue.rows("doorway", 8, "monitor")
        used = train.selection("doorway") + queue.rows("doorway", 8, "dev")
        self.assertEqual({r["split"] for r in panel}, {"dev"})
        self.assertEqual(len({r["id"] for r in panel}), 232)
        self.assertFalse({r["id"] for r in panel} & {r["id"] for r in used})

    def test_plateau_requires_two_stable_intervals(self):
        curves = [{k: 60 for k in range(105, 113)} for _ in range(5)]

        def check(xs):
            return plateau.checks(curves, [{96: 60, 112: 60 + x} for x in xs], 112)

        flat = check([0.1] * 5)
        self.assertFalse(plateau.stable(None, flat))
        self.assertTrue(plateau.stable(flat, flat))
        for xs in ([3] * 5, [-3] * 5, [5, -5, 1, -1, 0]):
            self.assertFalse(plateau.stable(check(xs), flat))
            self.assertFalse(plateau.stable(flat, check(xs)))
        for c in curves:
            c[112] = 80
        self.assertFalse(plateau.stable(flat, check([0] * 5)))

    def test_cap_does_not_count_as_convergence(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(fit, "OUT", Path(tmp)),
            patch.object(plateau, "OUT", Path(tmp) / "plateau"),
        ):
            (fit.OUT / "continuation-only").touch()
            train.write(plateau.OUT / "preflight.json", [{}] * 15)
            dest = plateau.OUT / "plain"
            train.write(dest / "decision_28.json", {"plateau": False})
            plateau.run("plain", workers=1, seconds=10, max_m=28)
            self.assertEqual(
                json.loads((dest / "status.json").read_text()),
                {"status": "cap_reached", "at_m": 28},
            )

    def test_plateau_scheduling_and_pause(self):
        def dummy(team, last, deadline):
            return team

        with (
            ThreadPoolExecutor(3) as pool,
            patch.object(fit, "extend", dummy),
            patch.object(plateau, "evaluate", return_value=True) as evaluate,
            patch.object(Path, "exists", return_value=False),
        ):
            self.assertTrue(plateau.stage(pool, "plain", 112, time.monotonic() + 60))
            self.assertEqual(evaluate.call_count, 5 * (15 + 16 + 15 + 36))
            with patch.object(fit, "extend", return_value=None):
                self.assertFalse(plateau.stage(pool, "plain", 112, time.monotonic()))

    def test_supervision_queue(self):
        q = supervision
        self.assertEqual(len(set(q.teams())), 45)
        paths = [p for team in q.teams() for *_, p in q.parts(team)]
        self.assertEqual(len(paths), 5040)
        self.assertEqual(len(set(paths)), len(paths))
        plan = list(q.parts(q.teams()[0]))
        self.assertEqual([j for _, j, _, _ in plan[:63]], list(range(1, 64)))
        ordered = [
            row["id"] for _, j, start, _ in plan if j == 64 for row in q.rows(j)[start : start + 16]
        ]
        expected = budget.score.panel("corner") + train.missions("corner", ["test", "heldout"])
        self.assertEqual(ordered, [row["id"] for row in expected])
        self.assertEqual(len(ordered), 776)

    def test_preserved_prefix(self):
        self.assertEqual(len(set(fit.TEAMS)), 30)
        for env in fit.ARMS:
            for s in range(5):
                original = train.schedule(env, s)
                stream = fit.schedule(env, s)
                self.assertEqual(stream[: len(original)], original)
                self.assertEqual(len(stream), max(fit.marks(env)))
                self.assertEqual(fit.marks(env)[len(original)], 64)

    def test_output_paths(self):
        jobs = list(queue.transfer())
        new = [j[0] for j in jobs if fit.OUT in j[0].parents]
        self.assertEqual(len(jobs) - len(new), 4 * 5 * 48)
        self.assertEqual(len(new), 1226)
        for team in fit.TEAMS:
            new.extend(x[0] for x in queue.checkpoints(team))
        self.assertEqual(len(set(new)), 4586)
        self.assertTrue(all(fit.OUT in p.parents for p in new))

    def test_report_uses_the_run_that_produced_the_checkpoint(self):
        for env, size in (("doorway", 8), ("corner", 4)):
            for index, source in ((1, train.ROOT), (64, train.ROOT), (65, fit.OUT)):
                jobs = list(queue.shards(env, size, "plain", 0, index, "dev"))
                self.assertEqual(len(jobs), 1)
                self.assertIn(source, jobs[0][0].parents)
            for index, source in ((64, train.ROOT), (80, fit.OUT)):
                jobs = queue.shards(env, size, "plain", 0, index, "original")
                self.assertTrue(all(source in job[0].parents for job in jobs))

    def test_size_matched_fresh(self):
        four, eight = [list(queue.fresh(size)) for size in (4, 8)]
        self.assertEqual(len({r["seed"] for r in eight}), 24)
        self.assertEqual(len(eight), 144)
        one = [r for r in eight if ";" not in r["faults"]]
        for a, b in zip(four, one, strict=True):
            for k in ("geometry", "faults", "noise", "seed"):
                self.assertEqual(a[k], b[k])
        self.assertEqual(sum(";" in r["faults"] for r in eight), 24)

    def test_validate_archive(self):
        if not next(queue.shards("corner", 4, "ours", 0, 64, "original"))[0].exists():
            self.skipTest("Archived scores unavailable")
        group = report.endpoint("corner", 4, "ours", 0, 64, "original", {})
        alltest = next(r for r in group if r["split"] == "test" and r["group"] == "all")
        self.assertEqual(alltest["episodes"], 70400)
        self.assertEqual(alltest["delivery"], 96.34375)

    def test_transfer_contrasts(self):
        fake = [
            {
                "size": n,
                "group": f"faulted reset {121000 + i}",
                "split": "fresh",
                "seed": s,
                "arm": arm,
                "delivery": 85 + s + i / 10 + (2 if n == 8 else -1) * (arm == "ours"),
            }
            for i in range(24)
            for s in range(5)
            for arm in ["ours", "dagger"]
            for n in (4, 8)
        ]
        tests = list(report.contrast(fake, "fresh", "faulted"))
        self.assertEqual([r["delta_pp"] for r in tests], [-1, 2, 3])
        self.assertEqual(tests[-1]["crossed_low"], 3)
        self.assertEqual(report.drift([0] * 5)["status"], "stable")
        self.assertEqual(report.drift([3] * 5)["status"], "rising")


class Supervision(unittest.TestCase):
    def test_target_retains_censored_fits(self):
        self.assertIsNone(evidence.sustained([90, 95, 80, 95, 95]))
        self.assertEqual(evidence.sustained([80, 90, 92, 90, 99]), 5)
        self.assertEqual(evidence.crossed(np.ones((5, 12)))["low"], 1.0)

    def test_caps(self):
        for cap in budget.CAPS:
            a = budget.allocation(cap)
            self.assertEqual(len(a), 400)
            self.assertEqual(sum(a[:5]), 16000)
            self.assertEqual(sum(a), cap)

    def test_independent_actor(self):
        for seed in pushers.SEEDS:
            cmd = pushers.command(seed, False)
            self.assertNotIn("--init_actor", cmd)
            self.assertNotIn("--init_nominal", cmd)
            self.assertEqual(cmd[cmd.index("--seed") + 1], str(seed))
            self.assertEqual(cmd[cmd.index("--p_fault") + 1], "0.0")

    def test_observer_keeps_rollout_identical(self):
        torch.set_num_threads(1)
        row = train.schedule("corner", 0)[1]
        m = train.build("corner", "ours")
        torch.manual_seed(313)
        before, stats = learn.rollout(m, row, 3)
        labels = budget.Labels(m)
        torch.manual_seed(313)
        after, record = learn.rollout(m, row, 3, observe=labels)
        self.assertEqual(record, stats)
        for a, b in zip(before, after, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(labels.queries, 3000)
        self.assertEqual(torch.cat(labels.items).shape[1], 16)


class Recovery(unittest.TestCase):
    def test_nonoverlapping_panels(self):
        seen = set()
        for panel, (_, size) in forks.PANELS.items():
            for i in range(size):
                rows = [forks.design(panel, i, c)[0] for c in forks.CONDITIONS]
                self.assertEqual(len({(q["geometry"], q["noise"], q["seed"]) for q in rows}), 1)
                self.assertNotIn(rows[0]["seed"], seen)
                seen.add(rows[0]["seed"])

    def test_fork_outcome_labels(self):
        d = torch.zeros(2, 4, 3)
        d[:, :, 0] = torch.tensor([[0, 70, 0, 130], [100, 0, 105, 0]])
        self.assertEqual(
            forks.labels(d).tolist(), [[[1, 0], [0, 0], [1, 0]], [[0, 1], [0, 0], [0, 1]]]
        )

    def test_hold_when_uncertain(self):
        p = torch.zeros(3, 1, 4, 3, 2)
        p[:, :, :, 1, 0] = 0.2
        p[:, 0, 3, 1, 0] = torch.tensor([0, 0, 1.0])
        gate = torch.tensor([[True, True, False, True]])
        eligible = torch.tensor([[True, False, True, True]])
        self.assertEqual(recognition.choice(p, gate, eligible).tolist(), [[2, 0, 0, 0]])
        self.assertFalse(recognition.choice(p.flip(-1), gate, eligible).any())

    def test_ablations_and_locality(self):
        z = torch.randn(16, 50)
        for kind in recognition.KINDS:
            net = recognition.Network(kind)
            torch.manual_seed(1)
            y = net(z)
            z2 = z.clone()
            z2[1:] += 10
            torch.manual_seed(1)
            self.assertTrue(torch.equal(y[0], net(z2)[0]))
            if kind == "snapshot":
                z2[:, 19:49] += 1000
                self.assertTrue(torch.equal(y[0], net(z2)[0]))
        with self.assertRaises(ValueError):
            recognition.training(None, ["confirm"], False)

    def test_auprc_ties(self):
        self.assertEqual(recognition.precision_recall(np.ones(4), np.ones(4)), 0.5)
        self.assertEqual(recognition.precision_recall(np.ones(4), np.zeros(4)), 1.0)


if __name__ == "__main__":
    unittest.main()
