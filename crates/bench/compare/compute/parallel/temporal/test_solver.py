"""Finite graphs, tangent lines, and all intermediate scan outputs."""

import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import solver as s

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "factor"))
import reference


def graph(data, penalty):
    """The independent solver expects positive weights and full level offsets."""
    states = []
    actions = []
    outcomes = []
    for t, layer in enumerate(data):
        for row in layer:
            for i, p in enumerate(row.transition):
                for j, weight in enumerate((1 - p, p)):
                    if weight:
                        outcomes.append((weight, row.rewards[i], 1, 2 * t + 2 + j))
                actions.append((row.prior if i else 1 - row.prior, len(outcomes)))
            states.append((0, 0, penalty, len(actions)))
    states.extend((value, 1, penalty, len(actions)) for value in (0, 1))
    return {
        "states": states,
        "actions": actions,
        "outcomes": outcomes,
        "levels": list(range(0, len(states) + 1, 2)),
    }


class Temporal(unittest.TestCase):
    def test_affine_suffixes_in_order(self):
        for size in (1, 2, 4, 16, 32):
            maps = [(Fraction(4, i + 2), Fraction(i % 5 - 2, 7)) for i in range(size)]
            value = Fraction(5, 11)
            seen = s.inputs(maps, value)
            for j in range(size - 1, -1, -1):
                self.assertEqual(value, seen[j])
                a, b = maps[j]
                value = a + b * value
        for maps in ([], [(0, 0)] * 3):
            with self.assertRaises(ValueError):
                s.inputs(maps, 0)

    def test_matches_high_precision_graph(self):
        for family in s.FAMILIES:
            for penalty in (1 / 4, 1 / 4096):
                rows = s.model(family, 4)
                exact = reference.solve(graph(rows, penalty), "reverse")
                for j, pair in enumerate(s.serial(rows, penalty)):
                    for i, (value, probability, gap) in enumerate(pair):
                        v = 2 * j + i
                        self.assertAlmostEqual(value, exact["values"][v], places=12)
                        self.assertAlmostEqual(
                            probability, exact["policy"][2 * v + 1], places=11
                        )
                        self.assertAlmostEqual(
                            gap, exact["q"][2 * v + 1] - exact["q"][2 * v], places=12
                        )

    def test_shift_preserves_policy_and_slope(self):
        for prior in (0.125, 0.375, 0.875):
            for gap in (0, 0.25, -0.25, 12, -99):
                raw, probability, slope = s.policy(0, gap, prior, 0.25)
                shifted = s.policy(-20, gap - 20, prior, 0.25)
                self.assertEqual((probability, slope), shifted[1:])
                self.assertAlmostEqual(raw, shifted[0] + 20, places=12)
                self.assertAlmostEqual(raw, probability * gap, places=12)

    def test_tangent_differs_from_probability(self):
        value, probability, slope = s.policy(0, 5 / 6, 0.2, 1)
        self.assertAlmostEqual(value, 1 / 3)
        self.assertAlmostEqual(probability, 2 / 5)
        self.assertAlmostEqual(slope, 16 / 25)
        for delta in (1e-4, -1e-4):
            nearby = s.policy(0, 5 / 6 + delta, 0.2, 1)[0]
            self.assertGreater(nearby, value + slope * delta)
            self.assertLess(abs(nearby - value - slope * delta), 1e-8)
            self.assertGreater(abs(nearby - value - probability * delta), 1e-5)

    def test_extreme_positive_support(self):
        # Squaring a posterior then dividing by its prior would overflow.
        rare = math.ulp(0.0)
        value, probability, slope = s.policy(0, 8, rare, 5)
        self.assertEqual((value, probability, slope), (3.0, 3 / 8, 1.0))
        value, probability, slope = s.policy(1e200, 0, 0.5, 1.0)
        self.assertEqual(value, 1e200)
        self.assertAlmostEqual(probability * 1e200, 0.5)
        self.assertEqual(slope, 0.0)
        for prior in (0, 1, math.nan):
            with self.assertRaises(ValueError):
                s.policy(0, 1, prior, 1)
        for penalty in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                s.policy(0, 1, 0.5, penalty)
        with self.assertRaises(ValueError):
            s.policy(0, math.inf, 0.5, 1)

    def test_every_completed_suffix_is_stationary(self):
        for family in s.FAMILIES:
            rows = s.model(family, 8)
            exact, suffix = s.induction(rows, 0.125)
            for method in ("Newton", "Midpoint", "Posterior", "Jacobi"):
                guess = [0.0] * 7 + [1.0]
                for j in range(8):
                    local = s.solve_rows(rows, guess, 0.125, method)
                    report = s.readout(rows, local, guess, 0.125)
                    for x, y in zip(guess[-1 - j :], suffix[-1 - j :], strict=True):
                        self.assertAlmostEqual(x, y, places=12)
                    self.assertLessEqual(
                        abs(report.decisions[0][1][0] - exact[0][1][0]),
                        report.value_bound + 1e-12,
                    )
                    guess = s.update(local, guess, method)
                self.assertLess(report.value_bound, 1e-12)
                if method == "Jacobi":
                    self.assertEqual(guess, suffix)

    def test_all_action_pairs_and_accumulated_offset(self):
        # With identical transition rows, matching only equal actions gives K=0.
        a = s.Row(0.5, (0.0, -2.0), (0.0, 1.0))
        b = s.Row(0.5, (-2.0, 0.0), (0.0, 1.0))
        repeated = [(a, b)] * 4
        guess = [0.0, 0.0, 0.0, 1.0]
        local = s.solve_rows(repeated, guess, 0.25)
        report = s.readout(repeated, local, guess, 0.25)
        self.assertGreater(report.bounds[0][0][1], 0.9)
        self.assertGreater(abs(s.serial(repeated, 0.25)[0][0][2]), 0.5)
        # The offset can move even if the difference equation has zero slope.
        c = s.Row(0.5, (0.0, 0.0), (1.0, 1.0))
        d = s.Row(0.5, (1.0, 1.0), (1.0, 1.0))
        rows = [(c, d)] * 4
        report = s.readout(rows, s.solve_rows(rows, guess, 1), guess, 1)
        self.assertEqual(report.value_bound, 3.0)
        self.assertEqual(s.serial(rows, 1)[0][0][0] - report.decisions[0][0][0], 3.0)

    def test_wait_in_hard_limit_needs_all_waves_from_zero(self):
        # In the limit D(x)=max(0,x-price). At zero, only the flat piece is active.
        for h in (2, 4, 8, 16):
            price = 1 / (4 * h)
            guess = [0.0] * (h - 1) + [1.0]
            for step in range(h):
                maps = [(-price, 1.0) if x > price else (0.0, 0.0) for x in guess]
                root = max(0.0, guess[0] - price)
                self.assertEqual(root, 0.75 if step == h - 1 else 0.0)
                guess = s.inputs(maps, 1.0)
            self.assertEqual(s.inputs([(-price, 1.0)] * h, 1.0), guess)


if __name__ == "__main__":
    unittest.main()
