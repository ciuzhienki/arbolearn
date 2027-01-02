# usage: python3 -BS test_ties.py
"""Post hoc checks by integer convolution of three sums."""

import sys
import unittest
from collections import Counter
from fractions import Fraction as Q
from itertools import pairwise


def histories(schedule):
    """Condition on both hidden signs positive, using symmetry for the rest."""
    counts = {(0, 0, 0): 1}
    for f in schedule:
        updated = Counter()
        for (u, v, w), count in counts.items():
            updated[u + 1, v + 1, w + 1] += (5 + 2 * f) * count
            updated[u + 1, v - 1, w - 1] += (5 - 2 * f) * count
            updated[u - 1, v + 1, w - 1] += (3 + 2 * f) * count
            updated[u - 1, v - 1, w + 1] += (3 - 2 * f) * count
        counts = updated
    return counts


def accuracy(n, counts, amount):
    a, b = amount.as_integer_ratio()
    wins = expectation = 0
    for (u, v, w), mass in counts.items():
        score = b * (n - 1) * u - a * (v * w - u)
        expectation += mass * score
        wins += mass * ((score > 0) - (score < 0))
    if 4 * expectation != 16**n * b * n * (n - 1):
        raise ValueError("biased estimate")
    return Q(16**n + wins, 2 * 16**n)


def optimum(n, counts):
    cuts = sorted({Q((n - 1) * u, v * w - u) for u, v, w in counts if u != v * w})
    grid = [*cuts, cuts[0] - 1, cuts[-1] + 1]
    grid.extend((left + right) / 2 for left, right in pairwise(cuts))
    return max(accuracy(n, counts, amount) for amount in grid)


class Ties(unittest.TestCase):
    def test_stable(self):
        for n, tied, adjusted in (
            (4, Q(181, 256), Q(181, 256)),
            (8, Q(1650535, 2097152), Q(6649705, 8388608)),
        ):
            counts = histories([1] * n)
            self.assertEqual(sum(counts.values()), 16**n)
            self.assertEqual(accuracy(n, counts, Q(1, 2 * n)), tied)
            self.assertEqual(accuracy(n, counts, Q(3, 4)), adjusted)
            self.assertEqual(optimum(n, counts), adjusted)
            for (u, v, w), pp in counts.items():
                if u == 0:
                    margin = (
                        pp + counts[u, -v, -w] - counts[-u, v, -w] - counts[-u, -v, w]
                    )
                    self.assertEqual(
                        (margin > 0) - (margin < 0), (v * w < 0) - (v * w > 0)
                    )

    def test_boundaries(self):
        for n, tied, adjusted in (
            (4, Q(173, 256), Q(173, 256)),
            (8, Q(1576319, 2097152), Q(6234761, 8388608)),
        ):
            flat = histories([0] * n)
            changed = histories([1, -1] * (n // 2))
            self.assertEqual(changed, histories([1] * (n // 2) + [-1] * (n // 2)))
            self.assertEqual(changed, histories([1, -1, -1, 1] * (n // 4)))
            for counts in (flat, changed):
                for u, v, w in counts:
                    score = 2 * n * (n - 1) * u - (v * w - u)
                    expected = u or -v * w
                    self.assertEqual(
                        (score > 0) - (score < 0), (expected > 0) - (expected < 0)
                    )
            factor = Q(1, 2 * n)
            self.assertEqual(accuracy(n, flat, factor), accuracy(n, flat, Q(0)))
            self.assertEqual(accuracy(n, changed, factor), tied)
            self.assertEqual(accuracy(n, changed, Q(3, 4)), adjusted)
            self.assertLess(tied, accuracy(n, changed, Q(0)))


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS test_ties.py")
    unittest.main()
