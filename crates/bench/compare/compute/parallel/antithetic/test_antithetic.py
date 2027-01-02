"""Offline checks with independent sign and return calculations."""

import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import product

from law import (
    Trace,
    after_meeting,
    average,
    components,
    expectation,
    negate,
    pilot,
    score,
    variance,
)


class Coupling(unittest.TestCase):
    def test_quadratic_feedback(self):
        # A deterministic plant with random controls after the first action.
        def gain(a, tape):
            x = F(1)
            result = F(0)
            for t, z in enumerate((0, *tape)):
                u = -a if t == 0 else -x / 2 + F(z, 3)
                result -= F(7, 8) ** t * (x * x + F(u * u, 4))
                x = 3 * x / 4 + u
            return result - F(7, 8) ** 3 * x * x

        def pair(a, z):
            return (gain(a, z) + gain(a, negate(z))) / 2

        expected = gain(1, (0, 0)) - gain(0, (0, 0))
        for z in product((-1, 1), repeat=2):
            self.assertEqual(pair(1, z) - pair(0, z), expected)
        self.assertNotEqual(pair(0, (1, 1)), pair(0, (1, -1)))
        # A single step with zero terminal value ranks by immediate effort.
        self.assertGreater(expected, 0)
        self.assertLess(-F(1, 4), 0)

    def test_nonuniform(self):
        draws = (-1, -1, 2)

        def value(x):
            return F(x**3 - 1)

        self.assertEqual(sum(draws), 0)
        target = sum(map(value, draws)) / 3
        bad = [(value(z) + value(-z)) / 2 for z in draws]
        paired = Counter(
            (value(z) + value(w)) / 2
            for z, w in zip(draws, reversed(draws), strict=True)
        )
        self.assertEqual((target, set(bad)), (1, {-1}))
        self.assertEqual(expectation(paired), target)
        self.assertGreater(variance(paired), 0)

    def test_three_way_interaction(self):
        gaps = {z: F(1, 4) + z[0] * z[1] * z[2] for z in product((-1, 1), repeat=3)}
        plain, corrected = pilot(gaps)
        self.assertEqual(components(gaps), (0, 1, 0))
        self.assertEqual(expectation(corrected), expectation(plain))
        self.assertEqual(variance(corrected) - variance(plain), F(1, 24))

    def test_share_only_after_meeting(self):
        u, v = (1, 1, 1), (-1, -1, -1)
        left = {u: Trace((0, 1, 3), F(2))}
        right = {v: Trace((0, 2, 3), F(5)), (-1, -1, 1): Trace((0, 2, 3), F(7))}
        self.assertEqual(after_meeting(left, right, u, v), 5)
        right[v] = Trace((0, 2, 4), F(5))
        self.assertEqual(after_meeting(left, right, u, v), 3)

    def test_ties_and_multiplicity(self):
        data = (F(-1, 2), F(-1, 2), F(1, 2))
        direct = Counter(sum(z) / 4 for z in product(data, repeat=4))
        self.assertEqual(average(Counter(data), 4), direct)
        pos = score(direct, F(1))
        neg = score(direct, F(-1))
        self.assertEqual(pos.ties, F(24, 81))
        self.assertEqual(pos.errors + neg.errors, 1)
        self.assertEqual(score(direct, F(0)).errors, 0)


if __name__ == "__main__":
    unittest.main()
