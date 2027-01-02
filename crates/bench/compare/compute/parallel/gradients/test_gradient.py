"""Check the floating reference independently of the Go records and device."""

import unittest
from fractions import Fraction as F
from itertools import permutations
from math import fsum
from random import Random

from gradient import Correction, coefficients, correct
from rational import estimate


class GradientTests(unittest.TestCase):
    def test_occurrences(self):
        failure = [1.0, 0.2, 0.2, 0.0, 0.5]
        for n in range(1, 6):
            result = coefficients(failure[:n])
            exact = [0.0] * n
            for count, order in enumerate(permutations(range(n)), 1):
                before = 1.0
                for i in order:
                    exact[i] += before
                    before *= failure[i]
            for got, total in zip(result, exact, strict=True):
                self.assertAlmostEqual(got, total / count, places=14)

    def test_reference(self):
        rng = Random(90081)
        for _ in range(48):
            prior = [rng.randint(1, 10**12) for _ in range(rng.randint(1, 12))]
            lists = [
                [rng.randrange(len(prior)) for _ in range(rng.randint(1, 12))]
                for _ in range(rng.randint(2, 5))
            ]
            answers = {
                i: (rng.randint(2, 15), F(rng.randint(-100, 100), 100))
                for i in sorted(set().union(*lists))
            }
            y, v = estimate(prior, 2, 15, lists, answers)
            actual = correct(prior, 2, 15, lists, answers)
            self.assertAlmostEqual(fsum(actual.signed), 1.0, places=13)
            self.assertAlmostEqual(actual.payoff, float(v), places=13)
            p = [x / sum(prior) for x in prior]
            for a, b, c in zip(actual.gradient(p), p, y, strict=True):
                self.assertAlmostEqual(a, b - float(c), places=13)

    def test_long_lists(self):
        self.assertEqual(coefficients([1.0] * 65537), [1.0] * 65537)
        self.assertEqual(coefficients([0.0] * 1000), [0.001] * 1000)
        weights = coefficients([1.0] * 90 + [0.0])
        self.assertAlmostEqual(weights[-1], 1.0)
        for v in weights[:-1]:
            self.assertAlmostEqual(v, 0.5)

    def test_reads(self):
        class Paid:
            def __init__(self):
                self.access = []

            def __getitem__(self, i):
                self.access.append(i)
                return {2: (7, 0.0), 0: (7, 0.0)}[i]

        paid = Paid()
        got = correct([1, 2, 1], 1, 7, [[2, 2, 0], [0]], paid)
        self.assertEqual(got, Correction((0.25, 0.5, 0.25), 0.0))
        self.assertEqual(paid.access, [2, 0])

    def test_invalid(self):
        for prior, lo, hi, rows, answer in (
            ([1], 0, 2, [[0], [0]], (1, 1)),
            ([1], 1, 1, [[0], [0]], (1, 1)),
            ([0], 1, 2, [[0], [0]], (1, 1)),
            ([1], 1, 2, [[0]], (1, 1)),
            ([1], 1, 2, [[0], []], (1, 1)),
            ([1], 1, 2, [[0], [True]], (1, 1)),
            ([1], 1, 2, [[0], [-1]], (1, 1)),
            ([1], 1, 2, [[0], [0]], (3, 1)),
            ([1], 1, 2, [[0], [0]], (2, float("nan"))),
        ):
            with self.assertRaises(ValueError):
                correct(prior, lo, hi, rows, {0: answer})
        with self.assertRaises(KeyError):
            correct([1], 1, 2, [[0], [0]], {})
        for p in ((0.1,), (-1, 2), (0, 1), (float("nan"),)):
            with self.assertRaises(ValueError):
                Correction((1,), 1).gradient(p)


if __name__ == "__main__":
    unittest.main()
