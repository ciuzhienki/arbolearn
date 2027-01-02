"""Enumerate the partitions directly, including a strict variance comparison."""

import math
import unittest
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, pairwise, permutations, product
from statistics import mean, pvariance

from windows import cyclic, histogram, paired

# isort: split
from bounded.label import anchor


def cuts(word, k):
    for inside in combinations(range(1, len(word)), k - 1):
        endpoints = (0, *inside, len(word))
        yield tuple(word[a:b] for a, b in pairwise(endpoints))


def rotations(word):
    return [word[i:] + word[:i] for i in range(len(word))]


def pair_cuts(rows):
    parts = []
    for i in range(0, len(rows), 2):
        pair = rows[i : i + 2]
        parts.append(cuts(sum(pair, ()), len(pair)))
    for partition in product(*parts):
        yield sum(partition, ())


class WindowTests(unittest.TestCase):
    def test_conditioning_against_all_partitions(self):
        prior = (7, 5, 3, 11)
        scores = {0: 2, 1: 5, 2: 9}
        for rows in (
            ((2,), (0, 1, 1)),
            ((1, 1), (2,), (0, 2)),
            ((1,), (2,), (1, 0), (2, 2)),
        ):
            word = sum(rows, ())
            for method, cases in (
                (paired, pair_cuts(rows)),
                (cyclic, (r for t in rotations(word) for r in cuts(t, len(rows)))),
                (
                    histogram,
                    (r for t in set(permutations(word)) for r in cuts(t, len(rows))),
                ),
            ):
                laws = [anchor(prior, 2, 9, r, scores) for r in cases]
                result = method(prior, 2, 9, rows, scores)
                self.assertEqual(set(result), set(word))
                self.assertGreaterEqual(min(result.values()), 0)
                self.assertAlmostEqual(math.fsum(result.values()), 1.0, places=14)
                for i in result:
                    self.assertAlmostEqual(
                        result[i], mean(v[i] for v in laws), places=14
                    )

    def test_strict_variance_chain(self):
        # Only holding both highs changes the anchor. Four lows cannot fit in one list.
        atoms = []
        groups = defaultdict(list)
        for ones in combinations(range(6), 2):
            word = tuple(int(i in ones) for i in range(6))
            for rows in cuts(word, 4):
                together = any(r.count(1) == 2 for r in rows)
                high = F(2, 3) + F(together, 12)
                pair = (rows[0] + rows[1], rows[2] + rows[3])
                keys = (rows, pair, min(rotations(word)), ())
                atoms.append((rows, keys))
                for key in keys:
                    groups[key].append(high)
        self.assertEqual(len(atoms), 150)
        expectations = {key: mean(values) for key, values in groups.items()}
        for j, (method, numerator) in enumerate(
            zip((anchor, paired, cyclic, histogram), (189, 89, 29, 0), strict=True)
        ):
            values = []
            for rows, keys in atoms:
                exact = expectations[keys[j]]
                law = method((1, 1), 1, 2, rows, {0: 1, 1: 2})
                self.assertAlmostEqual(law[1], float(exact), places=14)
                values.append(exact)
            self.assertEqual(mean(values), F(17, 25))
            self.assertEqual(pvariance(values), F(numerator, 202_500))

    def test_two_label_witness_with_unpaid_actions(self):
        prior = (5, 13, 7)
        scores = {0: 3, 1: 8}
        a = F(5 * 3, 5 * 3 + 13 * 8)
        d = F((12 * 11 + 13 * 2) * 3, 11 * (13 * 8 + 12 * 3))
        self.assertGreater(d, a)
        for k in (4, 5, 8):
            tail = ((1,),) * (k - 4)
            adjacent = ((0,), (0, 1), (1,), (1, 1)) + tail
            across = ((1,), (1, 0), (0,), (1, 1)) + tail
            apart = ((0,), (1, 1), (0,), (1, 1)) + tail
            for method, rows, chance in (
                (paired, adjacent, F(1, 2)),
                (paired, across, 0),
                (cyclic, adjacent, F(2, k + 2)),
                (cyclic, across, F(2, k + 2)),
                (cyclic, apart, 0),
                (histogram, apart, F(4, (k + 1) ** 2)),
            ):
                law = method(prior, 2, 11, rows, scores)
                self.assertEqual(set(law), {0, 1})
                self.assertAlmostEqual(
                    law[0], float(a + (d - a) * chance / k), places=14
                )

    def test_fixed_boundaries_and_paid_reads(self):
        rows = ((0,), (1,), (0,), (2,))
        prior = (1, 2, 3, 4)
        scores = {0: 1, 1: 2, 2: 7}
        expected = anchor(prior, 1, 7, rows, scores)

        class Once:
            def __init__(self):
                self.left = dict(scores)

            def __getitem__(self, i):
                return self.left.pop(i)

        for method in (paired, cyclic, histogram):
            source = Once()
            got = method(prior, 1, 7, rows, source)
            self.assertFalse(source.left)
            self.assertEqual(set(got), set(scores))
            for i in got:
                self.assertAlmostEqual(got[i], expected[i], places=14)
            repeated = ((1,) * 9, (1,), (1, 1))
            self.assertEqual(method(prior, 1, 7, repeated, scores), {1: 1.0})

    def test_invalid_inputs(self):
        for method in (paired, cyclic, histogram):
            for rows in (((0,),), ((), (0,)), ((1,), (0,))):
                with self.assertRaises(ValueError):
                    method((1,), 1, 3, rows, {0: 1})
            with self.assertRaises(ValueError):
                method((1,), 1, 3, ((0,), (0,)), {0: 4})
        labels = tuple(range(17))
        with self.assertRaisesRegex(ValueError, "exponential"):
            histogram((1,) * 17, 1, 3, (labels, (0,)), dict.fromkeys(labels, 2))


if __name__ == "__main__":
    unittest.main()
