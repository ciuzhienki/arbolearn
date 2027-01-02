"""Small reference checks without any archived observations."""

import itertools
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dispatch
import evidence
import fit
import inference
from measure import Contrast
from readings import controls, schedules
from run import COUNTS


class BenefitTests(unittest.TestCase):
    def test_ridge_slope_and_constant_column(self):
        result = fit.ridge([[-1, 1], [1, 1]], [[-1], [3]])
        self.assertAlmostEqual(result[0], 1.0)
        self.assertAlmostEqual(result[1], 4 / 3)
        self.assertEqual(result[2], 0.0)

    def test_optima_and_ties_against_enumeration(self):
        rows = [(0, -1, 1, 0), (0, 2, 2, 2), (0, 0, 0, 0), (0, 3, 1, 2)]
        brute = {}
        for indices in itertools.product(range(4), repeat=4):
            levels = tuple(fit.LEVELS[i] for i in indices)
            total = sum(levels)
            score = sum(row[i] for row, i in zip(rows, indices))
            if total not in brute or score > brute[total][0]:
                brute[total] = (score, levels)
        self.assertEqual(dispatch.maximize(rows), brute)
        self.assertEqual(
            dispatch.maximize([[0] * 4] * 8)[16][1], (0, 0, 0, 0, 4, 4, 4, 4)
        )
        self.assertEqual([dispatch.quantize(x) for x in (0.5e-9, -0.5e-9)], [1, -1])

    def test_equal_gaps_and_variable_overhead_have_separate_bounds(self):
        self.assertEqual(evidence.estimate([0.0] * 50, 9).p, 1.0)
        self.assertAlmostEqual(
            evidence.estimate([-1.0] * 10, 32, 0.0).p, (32 / 33) ** 10
        )
        self.assertAlmostEqual(
            evidence.estimate([0.0] * 10, 9, 0.005).p, (1 - 0.005 / 9) ** 10
        )
        for count in (0, 1, 2, 100, 191):
            self.assertAlmostEqual(
                evidence.upper(count, 192, 0.05), inference.upper(count, 192)
            )
        q = evidence.upper(3000, 8192, 0.05 / 56)
        self.assertTrue(3000 / 8192 < q < 0.4 and math.isfinite(q))

    def test_cost_family_and_aliased_schedules(self):
        self.assertEqual(len(controls()), 8)
        work = schedules("contracts", 1)
        self.assertEqual(len(work), len(set(work)))
        self.assertEqual(schedules("lake8", 1), schedules("lake", 1))
        stats = evidence.Evidence()
        for task, n in COUNTS.items():
            for budget in (32, 128):
                for method, group in (
                    ("exact", evidence.EXACT),
                    ("save", evidence.SAVE),
                ):
                    for control in group:
                        obj = Contrast()
                        obj.by_panel = {"blind-a": [0.1] * n, "blind-b": [-0.2] * n}
                        obj.cost = [0] * (n * 2)
                        stats.contrasts[task, budget, method, control] = obj
        self.assertEqual(len(stats.paired().splitlines()), 141)


if __name__ == "__main__":
    unittest.main()
