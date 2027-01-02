# usage: python3 -BS test_review.py
"""Check confidence limits, shared controls, paired decisions, and missing data offline."""

import csv
import io
import math
import random
import tempfile
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import analysis as a
import design as d
import outcomes
from draws import ordered


class Paired(unittest.TestCase):
    def test_family_and_finite_sample_risk(self):
        self.assertEqual((a.TESTS, a.N, a.ORDER), (108, 1024, 46))
        self.assertLess(a.upper(29), 0.05)
        self.assertGreater(a.upper(30), 0.05)
        self.assertEqual(a.upper(1024), 1)
        with localcontext() as context:
            context.prec = 55
            for n in (0, 29, 30, 507, 1023):
                p = Decimal(a.upper(n))
                cdf = sum(
                    math.comb(1024, i) * p**i * (1 - p) ** (1024 - i)
                    for i in range(n + 1)
                )
                self.assertAlmostEqual(float(cdf), 0.05 / 108, places=11)

    def test_student_cutoff_by_quadrature(self):
        def integral(left, right):
            h = (right - left) / 8192

            def density(x):
                return (1 + x * x / 1023) ** -512

            odd = math.fsum(density(left + h * i) for i in range(1, 8192, 2))
            even = math.fsum(density(left + h * i) for i in range(2, 8192, 2))
            return h * (density(left) + density(right) + 4 * odd + 2 * even) / 3

        self.assertAlmostEqual(
            integral(a.CRITICAL, 30) / (2 * integral(0, 30)), 0.05 / 216, places=11
        )

    def test_union_and_panel_offsets(self):
        mean = [0.02] * 1024
        mean[512] = -0.051
        reset = [0.0] * 1024
        reset[511:514] = [-0.05, -0.051, -0.06]
        row = a.stats("transfer", "lake", mean, reset, (0.01, 0.03))
        self.assertEqual(
            (row["severe_mean"], row["severe_reset"], row["severe"]), (1, 2, 2)
        )
        self.assertEqual((row["panel"], row["offset"]), ("late_b", 1))
        self.assertEqual((row["reset_panel"], row["reset_offset"]), ("late_b", 2))
        self.assertEqual(row["passes"], 1)
        self.assertEqual(a.stats("local", "lake", mean, reset, (0, 0.03))["gain"], 0)

    def test_zeros_and_tail_positions(self):
        self.assertEqual(outcomes.gap(-1e-10, 0), 0)
        self.assertLess(outcomes.gap(-1.1e-10, 0), 0)
        rows = [(1.0, -1.0, 3.0, 4.0), (1e16, 1.0, -1e16, 0.0)]
        expected = [[], []]
        rng = random.Random(42)
        for _ in range(321):
            indices = [int(4 * rng.random()) for _ in range(4)]
            for draw, values in zip(expected, rows, strict=True):
                total = 0.0
                for i in indices:
                    total += values[i]
                draw.append(total / 4)
        bounds = [(sorted(v)[45], sorted(v)[-46]) for v in expected]
        self.assertEqual(ordered.python(rows, 42, 321, 46), bounds)

    def test_ceilings_exclude_other_masks_and_checkpoints(self):
        def mock(fit, name, threshold):
            score = (
                100 if not threshold or name.startswith("read") else int(name == "ema2")
            )
            return SimpleNamespace(mean=score, definition=(fit, name, threshold))

        labels = {
            "all_fixed": "swa2/1",
            "all_grid": "read9/0",
            "prefix_fixed": "swa3/1",
            "prefix_grid": "uniform/4",
            "planner": "plan/2",
        }
        cases = {"transfer": labels, "local": labels | {"all_fixed": "ema2/1"}}
        with patch.object(outcomes, "policy", side_effect=mock):
            rows = outcomes.evaluate(SimpleNamespace(fits=("A", "B")), cases)
        self.assertEqual(
            rows["transfer"]["prefix_matched"].definition, ("B", "swa2", 1)
        )
        self.assertEqual(rows["local"]["prefix_matched"].definition, ("B", "ema2", 1))
        self.assertEqual(rows["transfer"]["all_grid"].mean, 100)
        self.assertEqual(rows["transfer"]["all_best"].mean, 1)
        self.assertIs(rows["local"]["prefix_best"], rows["transfer"]["prefix_best"])

    def test_near_tied_ceiling_keeps_first_reset_payoff(self):
        def fake(fit, name, threshold):
            if name == "ema8":
                return SimpleNamespace(mean=1 + 5e-11, start=0.4)
            return SimpleNamespace(mean=float(name == "uniform"), start=0.5)

        options = {
            "all_fixed": "ema8/1",
            "prefix_fixed": "ema8/1",
            "all_grid": "ema8/1",
            "prefix_grid": "ema8/1",
            "planner": "plan/1",
        }
        with patch.object(outcomes, "policy", side_effect=fake):
            group = outcomes.evaluate(SimpleNamespace(fits=(1, 2)), {"local": options})
        self.assertEqual(group["local"]["all_best"].start, 0.5)
        self.assertEqual(group["local"]["all_fixed"].start, 0.4)

    def test_invalid_bootstrap_samples(self):
        for case in ([], [(1.0,)], [(math.nan, 1.0)], [(1.0, 2.0, 3.0), (1.0, 2.0)]):
            for implementation in (ordered.python, ordered.rust):
                with self.assertRaises(ValueError):
                    implementation(case, 12, 100, 3)

    def test_only_the_first_four_decide_learner_gate(self):
        tests = {}
        for key in a.KEYS:
            for j, pair in enumerate(a.COMPARISONS):
                tests[*key, *pair] = {
                    "gain": 1,
                    "harm": 0,
                    "risk_upper": 0.0,
                    "passes": int(j < 4),
                }
        summary = csv.DictReader(io.StringIO(a.gates(tests)), delimiter="\t")
        final = list(summary)[-1]
        self.assertEqual(
            (final["passes"], final["learner"], final["beats_plan"]), ("48", "12", "0")
        )

    def test_missing_panel_is_an_error(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "missing or extra"),
        ):
            d.inventory(Path(tmp), d.PANELS)


if __name__ == "__main__":
    unittest.main()
