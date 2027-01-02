"""Test structural assumptions, statistics, and audit failures without a research archive."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review
from packets import keys_for, split, stamp
from study import direction, risk, upper, verdict
from tables import analytic, frequencies, mixture, population, raw
from world import (
    evaluate,
    expanded,
    group,
    integral,
    rate,
    streams,
    support,
    tickets,
    validation,
    withheld,
)


class Checks(unittest.TestCase):
    def test_source_coverage_and_nested_bank(self):
        self.assertEqual(len(streams()), 8)
        bank = tickets("feedback", 832, 32)
        self.assertEqual(stamp(bank[:4]), 3344892793144814426)
        self.assertEqual(stamp(bank), 12120409680718497619)
        self.assertEqual(support("complete"), (98, 28, 56))
        self.assertEqual(support("alias"), (56, 28, 56))
        self.assertEqual(support("gap"), (70, 21, 42))
        complete = group(bank, 4)
        self.assertEqual(withheld(complete), complete)
        with patch("world.source", return_value=(4, 0)), self.assertRaises(ValueError):
            withheld(complete)
        for k, v in group(bank, 4, True).items():
            self.assertNotEqual(k[1], 2)
            self.assertEqual(v, group(bank, 4)[k])

    def test_two_period_reversal_and_missing_capacity(self):
        for scale in [1.0, 0.25]:
            for x, y in [(0.4, 0.0), (0.6, 1.0)]:
                pick = x if x > 0.5 else y
                self.assertAlmostEqual(scale * (max(x, y) - pick), 0.4 * scale)
        p, q = [rate("feedback", 6, z, 0) for z in [1, 3]]
        self.assertEqual((p, q), (16 / 64, 40 / 64))
        left = 1 / 16 + p / 8
        right = 1 / 16 + q / 8
        self.assertLess(left, left + 0.1 / 4)
        self.assertLess(left + 0.1 / 4, right)

    def test_continuous_bids_and_empirical_labels(self):
        self.assertAlmostEqual(integral((1 / 16, 0.0), 0, (1 / 16, 0.0)), 5 / 64)
        rows = group([[0.25] * 56] * 4, 4)
        policy = expanded([0.0] * 28)
        self.assertAlmostEqual(validation(rows, policy), 1 / 8 + 1.5 / 16)
        self.assertEqual(raw("W", False, rows), raw("E", False, rows))
        self.assertEqual(analytic("T", False, frequencies(rows), 4)[1], 0)

    def test_exact_law_and_grouping(self):
        for law in ("external", "feedback", "weak", "strong"):
            truth = expanded(population(law, "T"))
            optimum, err = evaluate(law, truth, truth)
            self.assertEqual(err, 0.0)
            value, error = evaluate(law, expanded(population(law, "B")), truth)
            self.assertGreaterEqual(optimum + 1e-12, value)
            self.assertEqual(error < 1e-12, law in {"external", "feedback"})

    def test_projection_and_rejections(self):
        self.assertEqual(
            mixture("L", [0] * 4 + [1] * 4, 1, False),
            ([0.0, 0.0, 0.3, 0.3, 0.7, 0.7, 1.0, 1.0], 4),
        )
        self.assertEqual(
            mixture("L", [1, 2, 3, 4, 4, 5], 8, True),
            ([k / 8 for k in (1, 2, 2, 3, 3, 4, 4, 5)], 0),
        )
        with self.assertRaises(ValueError):
            raw("W", True, {})
        with self.assertRaises(ValueError):
            mixture("B", [], 1, True)
        with self.assertRaises(ValueError):
            group([[0.5] * 56] * 3, 4)

    def test_screen_gate_and_union(self):
        self.assertLess(upper(1, 160), 0.05)
        self.assertGreater(upper(2, 160), 0.05)
        self.assertEqual(risk([[-0.025, 0.025, 0], [-0.03, 0.04, -0.025]])[:2], (2, 1))
        self.assertEqual(direction([0.003] * 160, 0.0005)[-1], 0)
        self.assertEqual(direction([0.003, 0.004] * 80, 0.0005)[-1], 1)
        self.assertEqual(direction([0.00055, 0.00056] * 80, 0.0005)[-1], 0)
        self.assertEqual(verdict([("feedback", 12, 12, 5, 5, 0.8, 0.6, 0)])[-1], 0)

    def test_optimization_order_and_locked_sources(self):
        for index in [0, 7, 101]:
            options = keys_for(index, False, None)
            self.assertEqual(len(set(options)), 48)
            self.assertEqual(min(options, key=split), "N0.128.L")
        self.assertEqual(len(review.locked()), 64)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                review.review(Path(d))
            with (
                patch.object(review, "sources", return_value="wrong digest"),
                self.assertRaises(ValueError),
            ):
                review.locked()


if __name__ == "__main__":
    unittest.main()
