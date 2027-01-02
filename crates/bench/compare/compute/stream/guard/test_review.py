# usage: python3 -BS test_review.py
"""Exercise the fallback decisions with synthetic data and the Python standard library."""

import math
import statistics as st
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import contrasts as c
import inspect_runs
from design import CONTROL, DIR, candidates, shortlist


class Selection(unittest.TestCase):
    def test_only_seven_fixed_weight_choices_in_second_grid(self):
        options = candidates(768)
        self.assertEqual(len(options["fixed"]), 20)
        self.assertEqual(len(options["ema_swa"]), 7)
        self.assertNotIn("uniform", options["ema_swa"])
        self.assertNotIn("guard", options["fixed"])
        self.assertNotIn("stable", options["fixed"])

    def test_tolerance_orders_controls(self):
        scores = {"512": 1 - 1e-13, "576": 1 - 5e-13, "uniform": 1, "swa2": 1}
        self.assertEqual(shortlist(scores, scores, 3), ["576", "512", "uniform"])

    def test_integer_counts_retain_exact_ties(self):
        def rank(n):
            return [[1, 0]] * n + [[0, 1]] * (66 - n)

        points = [rank(n) for n in (0, 23, 10, 31, 12, 12, 12, 12, 12)]
        trace = inspect_runs.integer_trace(points)
        self.assertEqual([row[1] for row in trace], [1, 2, 3, 1, 2, 3, 4, 5, 6])

    def test_missing_records_are_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-BS", DIR / "review.py", "--records", Path(folder)],
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing fallback records", result.stderr)
        self.assertEqual(result.stdout, "")


class Inference(unittest.TestCase):
    def test_clip_individual_differences_once(self):
        deltas = list(map(c.clipped, [1.2e-10, 0.9e-10, -1e-10, 1e-10]))
        self.assertEqual(c.intervals.clusters(deltas), [0.6e-10, 0.0])

    def test_severe_threshold_and_shared_pair(self):
        values = [-1.0, -1.0, -1.01, -1.01] + [0.0] * (c.N - 4)
        result = c.infer(values, 1, (-1.0, 0.0))
        self.assertEqual((result["pairs_severe"], result["severe"]), (1, 2))
        self.assertAlmostEqual(result["worst5"], -4.02 / 52)
        self.assertLess(c.upper(11), 0.05)
        self.assertGreater(c.upper(12), 0.05)
        self.assertAlmostEqual(c.upper(0), 1 - (0.05 / 30) ** (1 / 512))

    def test_single_comparison_power(self):
        quantile = c.intervals.critical(512, c.TAIL)
        self.assertAlmostEqual(
            (quantile + st.NormalDist().inv_cdf(0.8)) / math.sqrt(512),
            0.178,
            delta=0.002,
        )
        mass = 0.985**512
        probability = mass
        for j in range(11):
            mass *= (512 - j) / (j + 1) * 0.015 / 0.985
            probability += mass
        self.assertAlmostEqual(probability, 0.911, delta=0.001)

    def test_constant_or_opposite_panels_supply_no_gain(self):
        for panel in [[1.0] * c.N, [1.0] * 512 + [0.0] * 512]:
            self.assertFalse(c.infer(panel, 1, (0.5, 1.0))["gain"])
        positive = [0.1, 0.1, 0.2, 0.2] * 256
        self.assertTrue(c.infer(positive, 1, (0.1, 0.2))["passes"])
        self.assertTrue(c.infer([-x for x in positive], 1, (-0.2, -0.1))["harm"])

    def test_one_inconclusive_comparison_blocks_a_recommendation(self):
        outcomes = {
            (i, 768, name): {"gain": 1, "harm": 0, "upper_risk": 0.02, "passes": 1}
            for i in range(6)
            for name in CONTROL
        }
        self.assertIn("all\t30\t30\t0\t0\t30\t30\t1", c.gate(outcomes))
        outcomes[1, 768, "exchange"].update(gain=0, passes=0)
        self.assertIn("all\t30\t29\t0\t1\t30\t29\t0", c.gate(outcomes))


if __name__ == "__main__":
    unittest.main()
