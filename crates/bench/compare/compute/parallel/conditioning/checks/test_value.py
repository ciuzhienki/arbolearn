"""Small regression tests for the two development recurrences."""

import math
import unittest
from itertools import permutations

from value import balanced, fold, mirror, progressive


class ContinuationTests(unittest.TestCase):
    def test_balance_by_explicit_payment_order(self):
        p = [10, 3, 2]
        lo, hi = 1, 4
        paid = {0: (2, 0.5), 1: (1, -1), 2: (3, 1)}
        outside = [1, 1, 2]
        s = lo / hi
        a, b, d = 1 / 3, 2 / 3, 1 / 3
        g = d + s * b
        c = (1 - s) * d / g

        def path(order):
            y = 0
            for h in reversed(range(len(order))):
                m, q = paid[order[h]]
                x = m / hi
                r = g * (1 - x) / ((a + d) * (1 - s))
                u = 0.5 + (q - 0.5) * g * x / (a + d * x)
                target = 0.5 - u
                lower = (1 - r) * (u - 1) / ((1 - c) * r)
                upper = (1 - r) * (u + 1) / ((1 - c) * r)
                delta = min(max(target, lower), upper)
                if h + 1 == len(order):
                    y = u + c * r * delta
                else:
                    y = (1 - r) * u - (1 - c) * r * delta + r * y
                self.assertLessEqual(abs(y), 1 + 1e-14)
            return y

        want = math.fsum(map(path, permutations(outside))) / 6
        self.assertAlmostEqual(balanced([1, 0, 1, 2], p, {0}, lo, hi, paid), want)

    def test_progressive_known_hits_and_mirror(self):
        paid = {0: (4, -0.9), 1: (1, 0.75), 2: (4, 1)}
        args = ([1, 2, 5], {0}, 1, 4, paid)
        self.assertEqual(progressive([0, 0], *args), -0.9)
        self.assertAlmostEqual(
            progressive([1, 1, 0, 2], *args), progressive([1, 2], *args)
        )
        row = [0, 1, 1, 2]
        self.assertAlmostEqual(mirror(row, *args), mirror(row[2:] + row[:2], *args))
        self.assertAlmostEqual(mirror(row, *args), mirror(row[::-1], *args))

    def test_constant_and_invalid_inputs(self):
        rows = [[0], [0, 1, 1], [2], [3]]
        replies = {i: (i + 1, -0.125) for i in range(4)}
        for f in (balanced, progressive, mirror):
            self.assertAlmostEqual(fold(f, [1] * 4, 1, 4, rows, replies), -0.125)
            with self.assertRaises(ValueError):
                fold(f, [0] * 4, 1, 4, rows, replies)
            with self.assertRaises(ValueError):
                fold(f, [1] * 4, 1, 4, [[]], replies)


if __name__ == "__main__":
    unittest.main()
