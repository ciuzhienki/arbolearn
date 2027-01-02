"""Synthetic independent checks of cert.py. No external dependencies."""

import unittest
from fractions import Fraction as F
from itertools import product
from random import Random

from cert import (
    Certificate,
    certify,
    float_down,
    lower_bound,
    pooled_lower_bound,
    verify,
)
from invert import required


def primal(weights, low, query):
    """Direct original piecewise expression in exact rational arithmetic."""
    total = sum(weights)
    risk = F(0)
    for w, l, d in zip(weights, low, query, strict=True):
        pi = F(w, total)
        lower = F(l, total - w + l)
        if (1 - d) * pi > lower:
            risk += ((1 - d) * pi - lower) ** 2 / (d * (1 - d))
    return risk


def independent_primal(w, low, budget):
    """Slow independent derivative bisection followed by feasible rounding."""
    terms = [(x / sum(w), l / (sum(w) - x + l)) for x, l in zip(w, low, strict=True)]

    def point(lam):
        out = []
        for top, lo in terms:
            left, right = 0.0, 1 - lo / top
            for _ in range(60):
                d = (left + right) / 2
                if d and ((top - lo) / d) ** 2 - (lo / (1 - d)) ** 2 > lam:
                    left = d
                else:
                    right = d
            out.append(left)
        return out

    left, right = 0.0, 1.0
    while sum(point(right)) > budget:
        right *= 2
    for _ in range(65):
        mid = (left + right) / 2
        if sum(point(mid)) > budget:
            left = mid
        else:
            right = mid
    # Scale to the exact available mass. Feasibility is all we need.
    xs = list(map(F, point(right)))
    ratio = F(budget) / sum(xs)
    assert all(0 <= x * ratio <= 1 for x in xs)
    return primal(w, low, [x * ratio for x in xs])


class Tests(unittest.TestCase):
    def test_homogeneous_jensen(self):
        w, l = (7,) * 20, (2,) * 20
        for budget in (1, 5, F(7, 3), 15, 20):
            x = lower_bound(w, l, budget)
            opt = primal(w, l, [F(budget, 20)] * 20)
            self.assertLessEqual(x, opt)
            self.assertLess(opt - x, F(1, 10**17))
            self.assertLessEqual(F(float_down(x)), x)

    def test_heterogeneous_near_optimum(self):
        for w, l, b in [
            ((32, 16, 4, 3, 2), (10, 4, 3, 3, 1), F(1, 3)),
            ((9000, 80, 70, 47, 12, 1), (2000, 26, 10, 35, 9, 1), 1),
            ((5, 9, 1, 1, 2, 11), (4, 2, 1, 1, 1, 2), F(7, 4)),
        ]:
            exact = lower_bound(w, l, b)
            upper = independent_primal(w, l, b)
            self.assertLessEqual(exact, upper)
            self.assertLess(upper - exact, F(1, 10**17))
            self.assertEqual(exact, verify(w, l, b, certify(w, l, b)))

    def test_arbitrary_witnesses_are_lower_bounds(self):
        w, l, b = (12, 7, 4), (2, 3, 1), F(7, 8)
        feasible = [
            primal(w, l, [F(x, 8) for x in xs])
            for xs in product(range(1, 8), repeat=3)
            if sum(xs) <= 7
        ]
        grid = min(feasible)
        rng = Random(731)
        proposals = [certify(w, l, b, steps=1, bits=1), certify(w, l, b)]
        for _ in range(300):
            proposals.append(
                Certificate(
                    4, rng.randrange(40), tuple(rng.randrange(50) for _ in range(3))
                )
            )
        for c in proposals:
            self.assertTrue(0 <= verify(w, l, b, c) <= grid)
        for invalid in [
            Certificate(1, -1, (2, 2, 2)),
            Certificate(2, 0, (1, 1)),
            Certificate(3, 1, (1, -2, 1)),
        ]:
            with self.assertRaises(ValueError):
                verify(w, l, b, invalid)

    def test_aggregate_budget(self):
        a = ((7,) * 10, (2,) * 10)
        free = ((1, 2, 3), (1, 2, 3))
        b = F(3, 2)
        pooled = pooled_lower_bound([a, free], b)
        correct = lower_bound(*a, 2 * b) / 2
        self.assertEqual(pooled, correct)
        self.assertLess(pooled, lower_bound(*a, b) / 2)
        self.assertEqual(pooled_lower_bound([a, a], b), lower_bound(*a, b))

    def test_degenerate_and_concentrated_cases(self):
        self.assertEqual(lower_bound([90], [1], 0), 0)
        self.assertEqual(lower_bound([1, 3], [1, 3], 0), 0)
        self.assertEqual(lower_bound([2, 3], [1, 2], 2), 0)
        with self.assertRaises(ValueError):
            lower_bound([2, 3], [1, 2], 0)
        for mass in (10**18, 10**50):
            w, low = (mass, 30), (mass // 5, 10)
            self.assertEqual(mass / (mass + 30), 1.0)
            value = lower_bound(w, low, F(1, 3), bits=256)
            self.assertGreater(value, 0)
            self.assertLessEqual(value, primal(w, low, [F(1, 6)] * 2))
        self.assertEqual(
            lower_bound([0.25, 0.75], [0.125, 0.25], F(1, 3)),
            lower_bound([2, 6], [1, 2], F(1, 3)),
        )

    def test_inverse_budget(self):
        rows = [([4, 4], [1, 1])]
        self.assertEqual(required(rows, 0), F(6, 5))
        for price in (F(1, 2), F(1), F(11, 10)):
            target = primal([4, 4], [1, 1], [price / 2] * 2)
            bound = required(rows, target)
            self.assertLessEqual(bound, price)
            self.assertLess(price - bound, F(1, 10**14))
            self.assertEqual(required(rows + rows, target), bound)
        self.assertEqual(required(rows, 10**350), 0)
        self.assertEqual(required([([1, 5], [1, 5])], F(1, 10)), 0)
        with self.assertRaises(ValueError):
            required(rows, -1)
        with self.assertRaises(ValueError):
            required([], 0)

    def test_rounding_direction(self):
        for x in (F(-1, 3), F(1, 3), F(-1, 10**400), F(1, 10**400)):
            self.assertLessEqual(F(float_down(x)), x)

    def test_reject_invalid(self):
        for w, l, b in [
            ([], [], 1),
            ([9], [1, 1], 1),
            ([1, 2], [0, 1], 1),
            ([1], [2], 2),
            ([3, 4], [1, 2], -1),
        ]:
            with self.assertRaises(ValueError):
                lower_bound(w, l, b)
        with self.assertRaises(ValueError):
            pooled_lower_bound([], 1)


if __name__ == "__main__":
    unittest.main()
