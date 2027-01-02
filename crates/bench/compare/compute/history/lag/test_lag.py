"""Small deterministic checks that need neither Burn nor research data."""

import math
import unittest
from unittest.mock import patch

import design_lag as d
import evidence
import gates
from design_lag import BUDGETS, TASKS
from stats import SCALE, resampled


class Lag(unittest.TestCase):
    def test_selection(self):
        labels = [0.0] * 100
        labels[0] = 0.2 - 1e-11
        labels[15] = 0.2
        labels[16 * 5 + 7] = 0.8
        labels[98] = 0.8
        rows = {(task, n): [labels] * 64 for task in TASKS for n in BUDGETS}
        fixed, *_ = d.tune(rows)
        for recipe, planner in fixed.values():
            self.assertEqual(recipe[5:], [(5, 7), (4, 0), (3, 0), (2, 0), (0, 0)])
            self.assertEqual(planner, 1)
        self.assertEqual(len({*d.GRID}), 97)

    def test_dates_and_readouts(self):
        self.assertEqual(len(set(evidence.dates(336) + evidence.dates(672))), 15)
        path = [[float(i)] for i in range(9)]
        for rule, expected in enumerate(
            (4.0, 5.0 + 3 * 0.75**8, 7.0 + 0.5**8, 7.5, 7.0, 6.0, 5.0)
        ):
            self.assertEqual(evidence.average(path, rule)[0], expected)
        self.assertEqual(
            [evidence.average(path, r)[0] for r in range(7, 16)], list(range(9))
        )

    def test_reduction_and_policy(self):
        model = [0.0] * 227
        model[96] = 1.0
        model[129] = 2.0
        model[226] = 2.0
        scores = tuple(evidence.forecast(model, (0.5,)))
        self.assertEqual(scores, (0.0, 2.0, 2.0) * 6)
        self.assertEqual(d.e.panel.policy(scores), bytes([1] * 6))
        for task in TASKS:
            table = d.exact_table(task, (0.0, 0.25, 0.5, 0.75, 1.0))
            values, q = d.backward(table)
            policy = d.e.panel.policy(q)
            returns = d.metrics(table, q, policy, q, None)
            self.assertAlmostEqual(returns[0], math.fsum(values) / 30)
            self.assertEqual(returns[2:6], (0, 1, 1, 0))

    def test_chronological_sum_and_witness(self):
        self.assertEqual(evidence.feedback((2**30, 2**-24, -(2**30))), 0.0)
        arm = {"picks": [0, 0]}
        schedule = {1: (0.0,) * 227}
        evidence.next_picks(arm, schedule, (0.0,) * 5, [0, 0])
        arm["picks"][1] = 1
        with self.assertRaises(ValueError):
            evidence.next_picks(arm, schedule, (0.0,) * 5, [0, 0])

    def test_packed_picks(self):
        trits = [i % 3 for i in range(20)]
        code = sum(a * 3**i for i, a in enumerate(trits))
        self.assertEqual(list(evidence.decode(code)), trits)
        with self.assertRaises(ValueError):
            list(evidence.decode(3**20))
        windows = [{"end": t, "outside": 0, "copies": t // 14 - 1} for t in BUDGETS]
        arm = {"windows": windows, "picks": [code] * 672}
        evidence.verify_picks(arm, 5, [trits] * 672)
        arm["picks"][350] += 1
        with self.assertRaises(ValueError):
            evidence.verify_picks(arm, 5, [trits] * 672)

    def test_clock_screen(self):
        cells = {("x", t, k): [0.002] * 128 for t in BUDGETS for k in range(10)}

        def flags():
            return gates.screen(cells, "x")[-3:]

        self.assertEqual(flags(), (1, 1, 1))
        cells["x", 336, 7][:2] = [-0.025] * 2
        self.assertEqual(flags(), (1, 1, 0))
        cells["x", 672, 2][0] = -0.025
        self.assertEqual(flags(), (1, 1, 0))
        cells["x", 672, 2][1] = -0.025
        self.assertEqual(flags(), (0, 1, 0))
        cells["x", 672, 2] = [0.003] * 128
        cells["x", 336, 0][64:] = [-0.002] * 64
        self.assertEqual(flags(), (0, 1, 0))
        self.assertEqual(gates.delta(0.0, 1e-10), 0.0)
        self.assertEqual(gates.delta(0.0, -1.1e-10), 1.1e-10)

    def test_intervals(self):
        self.assertLess(gates.upper(1, 1024), 0.01)
        self.assertGreater(gates.upper(2, 1024), 0.01)
        draws = next(resampled([[0.25] * 512 + [0.5] * 512], 3, 17291))
        self.assertEqual(draws, [384 * SCALE] * 3)
        with patch.object(gates, "DRAWS", 64):
            v = [0.001, 0.002] * 512
            low, high, *rest = gates.confidence(v, list(reversed(range(64))))[2:]
            self.assertEqual((low, high), (19 / (SCALE * 1024), 44 / (SCALE * 1024)))
            self.assertEqual(rest[-2:], [0, 0])


if __name__ == "__main__":
    unittest.main()
