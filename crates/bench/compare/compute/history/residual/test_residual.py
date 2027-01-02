"""Check moment algebra, omitted actions, and paired risk accounting without tapes."""

import math
import tempfile
import unittest
from pathlib import Path
from statistics import fmean, variance
from unittest.mock import patch

import correction as c
import panel
import review
import worker as w


class ResidualTests(unittest.TestCase):
    def test_paired_revaluation_and_terminal(self):
        rewards = (-1.0, 0.25, 0.5, -0.75)
        successors = (1, 0, 1, 1)
        sums = (
            sum(rewards),
            sum(r * r for r in rewards),
            sum(successors),
            sum(r * y for r, y in zip(rewards, successors, strict=True)),
        )
        with self.assertRaises(ValueError):
            c.statistics([sums] * 90, 1, [0.0] * 30)
        for high in (-2.0, 0.0, 3.0):
            q = [0.0, 0.0, 0.5, high] + [0.0] * 26
            data = c.statistics([sums] * 90, 4, q)
            samples = [
                r + 0.95 * (high if y else 0.5)
                for r, y in zip(rewards, successors, strict=True)
            ]
            self.assertAlmostEqual(data[0][0], fmean(samples))
            self.assertAlmostEqual(data[0][1], variance(samples) / 4)
            self.assertAlmostEqual(data[12][0], fmean(rewards))
            self.assertAlmostEqual(data[12][1], variance(rewards) / 4)

    def test_conflict_and_missing_evidence(self):
        seen = [True] * 90
        old = [(0.0, 0.25)] * 90
        recent = [(1.0, 0.25)] * 18 + [(0.0, 0.25)] * 72
        self.assertEqual(c.weights(old, recent, seen), [0.25] + [0.75] * 4)
        old[18] = (1e6, 0.0)
        seen[18] = False
        self.assertEqual(c.weights(old, recent, seen)[1], 0.75)
        row = c.shrink(
            [(0.0, 4.0, 0.0, 0.5)] * 90, [(2.0, 1.0, 1.0, 0.25)] * 90, [0.25] * 5
        )[4]
        self.assertEqual(row, (1.5, 0.8125, 0.75, 0.3125))

    def test_no_unsupported_switch(self):
        scores = [(0.0, 0.0), (1.0 + w.p.EPS, 1.0), (4.0, 0.0)] * 30
        seen = [True, True, False] * 30
        self.assertEqual(c.correct(bytes(30), scores, seen, 1), bytes(30))
        self.assertEqual(c.correct(bytes(30), scores, seen, 0), bytes([1]) * 30)
        scores[1] = (math.nextafter(1.0 + w.p.EPS, math.inf), 1.0)
        self.assertEqual(c.correct(bytes(30), scores, seen, 1)[0], 1)
        hidden = bytes([2]) * 30
        self.assertEqual(c.correct(hidden, scores, seen, 0), hidden)

    def test_model_completion(self):
        data = [(0.0, 0.0, i // 18, i // 18 / 4) for i in range(90)]
        seen = [i // 18 in (1, 3, 4) for i in range(90)]
        filled = c.complete(data, seen)
        self.assertEqual(filled[0], (1.0, 0.25))
        self.assertEqual(filled[36], (2.0, 0.5))
        self.assertEqual(filled[-1], (4, 1.0))
        right = c.complete(data, [i // 18 in (0, 1, 3) for i in range(90)])
        self.assertEqual(right[-1], (3.0, 0.75))
        with self.assertRaises(ValueError):
            c.complete(data, [False] * 90)

    @patch.dict(w.PANELS, tune=2, screen=2)
    def test_frozen_choices_and_risk(self):
        defaults = {
            k: 0.0 for k in (*c.FIXED, *c.TABLES, "A", "K", "R", "R0", "optimal")
        }
        tape = {
            (*k, s): [defaults.copy(), defaults.copy()]
            for k in w.m.KEYS
            for s in w.MODES
        }
        marker = "dispatch", 2, 336, "L"
        tape[marker][0][c.ONE[0]] = 1.0
        choices, _ = panel.tune(tape)
        self.assertEqual(choices["dispatch", 2, 336, "both", "G"], "F")
        self.assertEqual(choices[*marker, "KG"], c.ONE[0])
        for v in (2, 3):
            tape["dispatch", v, 336, "L"][0]["R"] = -0.025
        out = review.evaluate(tape, {k: [(0.0, 0, 0)] * 2 for k in tape}, choices)
        self.assertIn("dispatch\tL\tR\t2\t2\t1", out["risk.tsv"])
        self.assertIn("losses\t2\tFalse", out["decision.tsv"])

    def test_empty_and_bad_records(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            review.audit(Path(folder))
        with self.assertRaises(ValueError):
            panel.check_block([(0.0, 0.0, 1.0, 1.0)], 0, "reserve", 1, [673] * 5)


if __name__ == "__main__":
    unittest.main()
