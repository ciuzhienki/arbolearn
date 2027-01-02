"""Test the comparison schedule and exercise the serial audit on synthetic inputs."""

import unittest
from types import SimpleNamespace

import bounds
import tables


class Comparison(unittest.TestCase):
    def test_exact_budget_deadlines(self):
        for h in (512, 2048):
            for k in (4, 8):
                full = bounds.cost(h, "Newton", k)
                work, stages = bounds.deadlines(h, k)
                for j in range(stages + 2):
                    control = bounds.cost(h, "Jacobi", j)
                    self.assertEqual(j <= work, control.units() <= full.units())
                    self.assertEqual(j <= stages, control.stages <= full.stages)
                self.assertEqual(full.stages, bounds.cost(h, "Jacobi", stages).stages)
        self.assertEqual(bounds.deadlines(2048, 4), (11, 88))

    def test_no_short_horizon_inflation(self):
        base = set(tables.expected(bounds.first.schedules))
        extra = set(tables.expected(bounds.schedules))
        self.assertEqual(len(base), 2016)
        self.assertTrue(extra > base)
        self.assertTrue(all(x[1] in (512, 2048) for x in extra - base))
        self.assertEqual(len(extra), len(list(tables.expected(bounds.schedules))))

    def test_do_not_assume_monotonic_convergence(self):
        case = ("Example", 512, 64)
        successes = {"Posterior": {3}, "Midpoint": {5}, "Jacobi": {12, 13}}
        outcomes = {
            (*case, method, k, 0): SimpleNamespace(
                revised=SimpleNamespace(passed=lambda passed=k in good: passed)
            )
            for method, good in successes.items()
            for k in range(150)
        }
        self.assertEqual(tables.rivals(outcomes, case, 4), (3, -1, -1, 12))

    def test_equality_without_data(self):
        for method in tables.SCANS:
            self.assertEqual(bounds.cost(64, method, 4).units(), 18 * 64 - 19)
        self.assertEqual(bounds.cost(64, "Jacobi", 4).units(), 10 * 64 - 7)


if __name__ == "__main__":
    unittest.main()
