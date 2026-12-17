"""End-to-end checks on small, disposable training sets."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.matched import run, train
from experiments.matched.report import drift


class Pipeline(unittest.TestCase):
    def test_stability_is_equivalence(self):
        self.assertEqual(drift([0.1] * 5)["status"], "stable")
        self.assertEqual(drift([-4, -3, 0, 3, 4])["status"], "inconclusive")
        self.assertEqual(drift([4, 5, 6, 7, 8])["status"], "rising")

    def test_student_control_training_reload_and_score(self):
        # The odds of accidentally comparing different learners are largest in
        # the teacher ablation. Probe initialization, equal labels and divergence.
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(train, "ROOT", Path(d)),
            patch.object(train, "marks", lambda n: {5: 1, 6: 2}),
            patch.dict(train.base.N, {"doorway": 24}),
        ):
            train.write(Path(d) / "chosen/doorway/dagger.json", {"rate": 1.0})
            states = []
            info = []
            run.load.cache_clear()
            for arm in ("dagger", "clone"):
                train.fit("doorway", arm, 0)
                path = train.folder("doorway", arm, 0)
                records = [
                    json.loads(line) for line in (path / "progress.jsonl").read_text().splitlines()
                ]
                info.append(records)
                states.append([run.load("doorway", arm, 0, i)[0].pi.state_dict() for i in (1, 2)])
                item = (path / "test.jsonl", "doorway", arm, 0, 2, train.score.panel("doorway")[:1], 8)
                self.assertEqual(run.evaluate(item), 1)
                result = json.loads(item[0].read_text())
                self.assertEqual(result["model"], run.load("doorway", arm, 0, 2)[1])
                self.assertTrue(0 <= result["delivered"] <= 8)
            run.load.cache_clear()
            for layer in states[0][0]:
                self.assertTrue(torch.equal(states[0][0][layer], states[1][0][layer]))
            self.assertTrue(any(not torch.equal(v, states[1][1][k]) for k, v in states[0][1].items()))
            for left, right in zip(*info, strict=True):
                for key in ("mission", "start", "labels", "updates"):
                    self.assertEqual(left[key], right[key])
