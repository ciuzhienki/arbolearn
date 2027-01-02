"""Exercise the complete comparison logic on synthetic rows and known training starts."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import analyze
import readout
import review
import scores
import targets as d


class TestRetarget(unittest.TestCase):
    def test_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(ValueError):
                review.inventory(p)
            for name in d.FILES:
                (p / name).write_text("test")
            self.assertEqual(len(review.inventory(p).splitlines()), 10)
            (p / "extra").write_text("")
            with self.assertRaises(ValueError):
                review.inventory(p)

    def test_requests(self):
        mask = d.requests({"H": (0, 0), "HU": (0, 7), "R": (9, 5), "RU": (9, 7)})
        self.assertEqual(mask[0], 1)
        self.assertEqual(mask[9], 160)
        controls = {
            ("reserve", 2, 336, x): v
            for x, v in (("H", (0, 2)), ("K", (4, 4)), ("R", (9, 0)), ("E", (10, 6)))
        }
        m = d.methods(controls, ("reserve", 2, 336))
        self.assertEqual(m["W"], (6, 0))
        self.assertEqual(m["Y"], (11, 6))
        self.assertEqual(m["K"], (4, 4))

    def test_selection_and_locked_transfer(self):
        self.assertEqual(
            scores.choose(
                {(5, 1): 3.0, (3, 6): 3.0 - d.EPS / 2, (2, 6): 3.0 - 2 * d.EPS}
            ),
            (3, 6),
        )
        dummy = (0.0, 1.0, 0.0) * 30
        rows = []
        with patch.dict(d.PANELS, development=1):
            for job in d.jobs("development", "diagnostic", {}):
                pred = {
                    (v, t, i, a): dummy for v, i, t, arms in job.reads() for a in arms
                }
                rows.append((job, None, None, pred, None))
            fixed, _, _ = scores.tune(rows)
            self.assertEqual(len(fixed), 48)
            self.assertEqual(fixed["service", 3, 672, "K"], (0, 0))
            with self.assertRaises(ValueError):
                scores.tune([rows[0]])
        with self.assertRaises(ValueError):
            scores.tune([(d.Job("a", "service", 0, (), ()), None, None, None, None)])

    def test_missing_slots_cannot_change_the_empirical_policy(self):
        order = readout.orders(872)
        for i in range(6):
            self.assertEqual({row[0] for row in order[i::6]}, {0, 1, 2})
        rows = [(0.5, 0.5)] * 90
        broken = [
            r if a % 3 in order[a // 3][:2] else (math.nan, math.nan)
            for a, r in enumerate(rows)
        ]
        a = scores.planner(2, order, rows, True)
        b = scores.planner(2, order, broken, True)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 162)
        self.assertAlmostEqual(a[0], 0.5 * (1 + 0.95 + 0.95**2))
        self.assertEqual(a[17], 0.5)

    def test_oracle_and_clipped_ties(self):
        q = (0.0, 0.0, 0.0) * 30
        model = scores.values("dispatch", "seeds")
        result = scores.evaluate(q, model)
        self.assertEqual(result.actions, bytes(30))
        self.assertEqual(result.agreement, 0.5)
        self.assertAlmostEqual(result.value, scores.forward(result.actions, model))
        self.assertEqual(analyze.difference(0.0, d.EPS), 0.0)
        self.assertLess(analyze.difference(0.0, 2 * d.EPS), 0.0)

    def test_exact_limit_and_direction(self):
        self.assertEqual(analyze.FAMILY, 60)
        self.assertEqual(analyze.N, 2048)
        self.assertEqual(analyze.median_indices(2048), (943, 1104))
        self.assertLess(analyze.upper(6), 0.01)
        self.assertGreater(analyze.upper(7), 0.01)
        self.assertEqual(analyze.upper(2048), 1.0)
        for k in (0, 6, 7):
            p = analyze.upper(k)
            value = sum(
                math.comb(2048, j) * p**j * (1 - p) ** (2048 - j) for j in range(k + 1)
            )
            self.assertAlmostEqual(value, analyze.TAIL, places=14)
        self.assertEqual(
            analyze.verdict(0.001, 0.002, 0.001, 0.002, 0.01, 0.0), "forward_risk"
        )
        self.assertEqual(
            analyze.verdict(-0.002, -0.001, -0.001, -0.002, 0.01, 0.0), "loss"
        )
        self.assertEqual(analyze.verdict(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "constant")
        self.assertEqual(analyze.verdict(0.0005, 0.001, 0.001, 0.001, 0.0, 0.0), "open")
        self.assertEqual(analyze.verdict(-0.0001, 0.0001, 0.0, 0.0, 0.0, 0.0), "parity")

    def test_synthetic_severe_case(self):
        key = "dispatch", 3, 336, "seeds"
        baseline = scores.evaluate(
            (0.0, 0.0, 0.0) * 30, scores.values("dispatch", "seeds")
        )
        data = [({"K": baseline, "R": baseline}, None)] * 2048
        data[1035] = (
            {"K": baseline._replace(value=0.0), "R": baseline._replace(value=-0.025)},
            None,
        )
        formal, stats, case = analyze.compare(key, data, "RK")
        self.assertFalse(formal)
        self.assertEqual(stats[-2:], (1, 0))
        self.assertEqual(case[6:9], ("b", 11, -0.025))

    def test_synthetic_averages(self):
        models = [[v] * 227 for v in range(9)]
        self.assertEqual(readout.mean(models, 0), [4.0] * 227)
        self.assertEqual(readout.mean(models, 3), [7.5] * 227)
        self.assertEqual(readout.mean(models, 6), [5.0] * 227)
        self.assertAlmostEqual(readout.mean(models, 2)[0], 7.00390625)
        test = readout.infer([0.0] * 227, 30)
        self.assertEqual(readout.greedy(test), bytes(30))


if __name__ == "__main__":
    unittest.main()
