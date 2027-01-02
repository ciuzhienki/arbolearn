"""Integrate complete paid sets on small menus without the marginal formulas."""

import unittest
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import product

from floor import endpoints, masses, solve


def distribution(p, s, k):
    @cache
    def visit(seen):
        out = Counter()
        loop = F(0)
        for i, mass in enumerate(p):
            more = seen | {i}
            out[more] += s * mass
            carry = (1 - s) * mass
            if i in seen:
                loop += carry
            else:
                for subset, w in visit(more).items():
                    out[subset] += carry * w
        return {subset: w / (1 - loop) for subset, w in out.items()}

    empty = frozenset()
    whole = {empty: F(1)}
    for _ in range(k):
        new = Counter()
        for a, x in whole.items():
            for b, y in visit(empty).items():
                new[a | b] += x * y
        whole = new
    return whole


class FloorTests(unittest.TestCase):
    def test_all_sets(self):
        for p, q, k in (
            ([7], [-5], 2),
            ([1, 2], [-1, 1], 1),
            ([1, 2, 1], [-5, 0, 9], 4),
            ([2, 5, 7, 2], [0, -1, 0, 5], 3),
            ([2**60, 1, 1], [-100, 100, 1], 4),
        ):
            whole = distribution([F(i, sum(p)) for i in p], F(1, 5), k)
            self.assertEqual(sum(whole.values()), 1)
            intervals = Counter()
            counts = Counter()
            for v, n in zip(q, p, strict=True):
                counts[v] += n
            for subset, mass in whole.items():
                values = [q[j] for j in subset]
                intervals[min(values), max(values)] += mass
            for v, lo, hi in masses(counts, 1, 5, k):
                self.assertEqual(
                    lo, sum(w for (a, _), w in intervals.items() if v == a)
                )
                self.assertEqual(
                    hi, sum(w for (_, b), w in intervals.items() if v == b)
                )
            for factors in product((1, 3, 5), repeat=len(p)):
                result = solve(p, q, factors, 1, 5, k)
                z = sum(a * b for a, b in zip(p, factors, strict=True))
                mean = sum(
                    F(a * b * v, z) for a, b, v in zip(p, factors, q, strict=True)
                )
                self.assertEqual(result.mean, mean)
                for center, risk in [
                    (mean, result.biased),
                    (result.center, result.unbiased),
                ]:
                    outcomes = [
                        (max(a, min(b, center)), w) for (a, b), w in intervals.items()
                    ]
                    if center == result.center:
                        self.assertEqual(sum(v * w for v, w in outcomes), mean)
                    self.assertEqual(
                        sum(w * (v - mean) ** 2 for v, w in outcomes), risk
                    )

    def test_same_score_coordinate(self):
        # The projected mean can land exactly on an observed score.
        r = solve([1, 1, 1], [1, -1, 0], [5, 5, 4], 1, 5, 4)
        self.assertEqual(r.center, 0)
        self.assertEqual(r.biased, r.unbiased)
        self.assertGreater(r.unbiased, 0)

    def test_invalid(self):
        for p in ([], [0, 1], [1]):
            with self.assertRaises(ValueError):
                solve(p, [2, 3], [2, 4], 1, 5, 4)
        for m in ((0,), (6,)):
            with self.assertRaises(ValueError):
                solve([1], [0], m, 1, 5, 4)
        for low, high, k in ((0, 1, 2), (1, 1, 2), (1, 3, 0)):
            with self.assertRaises(ValueError):
                solve([1], [0], [1], low, high, k)

    def test_outward_rounding(self):
        self.assertEqual(endpoints([F(1, 3)] * 2, 1), (10**18 // 3, 10**18 // 3 + 1))
        self.assertEqual(endpoints([F(0), F(2)], 2), (5 * 10**17, 5 * 10**17))


if __name__ == "__main__":
    unittest.main()
