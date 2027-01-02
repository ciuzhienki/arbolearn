"""Exact checks of deployment laws, mixed senses, and inverse conditioning."""

import unittest
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import prod

from inverse import Interval, Row, audit, cdf_grid, normalize, scores

HALF = (F(1, 2), F(1, 2))
TWO = (F(1, 3), F(2, 3))
LAST = Row(F(1, 2), 1, HALF, TWO, (0, F(3, 4)), ((1,), (1,)))


def single(row):
    return audit(((row,),), (0,))[0]


class Inverse(unittest.TestCase):
    def test_three_actions(self):
        prior = normalize((1, 3, 4))
        z = normalize((2, 1, 1))
        for sense in (-1, 1):
            u, penalty = F(7, 5), F(5, 2)
            q = scores(u, penalty, prior, z, sense=sense)
            self.assertEqual(sum(p * x for p, x in zip(z, q, strict=True)), u)
            for a, p, x in zip(prior, z, q, strict=True):
                self.assertEqual(a / (1 + sense * (u - x) / penalty), p)
            row = Row(u, penalty, prior, z, q, ((1,),) * 3, sense=sense)
            self.assertEqual(single(row), Interval(0, 0))

    def test_saturation(self):
        self.assertEqual(single(LAST), Interval(0, 0))
        for p, d in (((0, 1), -F(1, 4)), ((1, 0), F(1, 2))):
            deployed = replace(LAST, policy=p)
            with self.assertRaises(ValueError):
                single(deployed)
            self.assertEqual(single(replace(deployed, proxy=TWO)), Interval(d, d))

    def test_grid(self):
        law = cdf_grid((F(1, 3), 1), 2)
        self.assertEqual(law, HALF)
        self.assertEqual(
            single(replace(LAST, policy=law, proxy=TWO)), Interval(F(1, 8), F(1, 8))
        )
        self.assertEqual(cdf_grid((0.5, 0.5, 1), 2), (F(1, 2), 0, F(1, 2)))
        self.assertEqual(cdf_grid((F(7, 8), 1), 2), (1, 0))
        self.assertEqual(cdf_grid((0, 1), 0), (0, 1))
        self.assertNotEqual(F(0.1) + F(0.9), 1)
        with self.assertRaises(ValueError):
            single(replace(LAST, policy=(0.1, 0.9)))
        self.assertEqual(sum(normalize((0.1, 0.9))), 1)

    def test_tangent(self):
        # The slope is (1/5,4/5) while the executed law is (1/3,2/3).
        row = replace(LAST, rewards=(0, 1))
        self.assertEqual(single(row), Interval(F(1, 30), F(1, 12)))
        reverse = replace(row, sense=-1, value=-row.value, rewards=(0, -1))
        self.assertEqual(single(reverse), Interval(-F(1, 12), -F(1, 30)))

    def test_mixed_layers(self):
        # The true last values are 1/2 and 1/4. The root scores are 0 and 3/4.
        for a, b, c in product((0, F(1, 2), 1), repeat=3):
            left = replace(LAST, policy=(1 - a, a), proxy=TWO)
            right = replace(
                LAST, policy=(1 - b, b), proxy=TWO[::-1], value=F(1, 4), sense=-1
            )
            root = replace(
                LAST,
                policy=(1 - c, c),
                proxy=TWO,
                rewards=(-F(3, 8), F(1, 4)),
                transitions=(HALF, (1, 0)),
            )
            first, second, end = audit(((root,), (left, right)), (0,))
            j0, j1 = F(3, 4) * a, F(3, 4) * b
            paid = (1 - c) * (-F(3, 8) + (j0 + j1) / 2) + c * (F(1, 4) + j0)
            losses = (F(1, 2) - j0, F(1, 4) - j1)
            self.assertEqual(second, Interval(min(losses), max(losses)))
            self.assertLessEqual(first.lower, F(1, 2) - paid)
            self.assertGreaterEqual(first.upper, F(1, 2) - paid)
            self.assertEqual(end.radius, 0)

    def test_small_probability(self):
        epsilon = F(1, 2**40)
        row = replace(LAST, value=0, rewards=(0, 0), policy=(1 - epsilon, epsilon))
        self.assertEqual(single(row).radius, 2**39 - 1)
        self.assertEqual(single(replace(row, proxy=HALF)), Interval(0, 0))

    def test_denominators(self):
        primes = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59)
        layers = []
        for d in primes:
            p = F(d, 256)
            layers.append((replace(LAST, value=0, rewards=(0, 0), policy=(1 - p, p)),))
        result = audit(layers, (0,))[0]
        self.assertEqual(result.upper.denominator, prod(primes))
        self.assertEqual(result.lower.denominator.bit_length(), 201)
        self.assertEqual(result.upper.denominator.bit_length(), 70)
        self.assertLessEqual(result.lower, 0)
        self.assertGreaterEqual(result.upper, 0)

    def test_validation(self):
        for fields in (
            {"policy": (0, 0)},
            {"policy": (-1, 2)},
            {"prior": (1, 0)},
            {"proxy": (1, 0)},
            {"sense": 0},
            {"penalty": 0},
            {"transitions": ((0,), (1,))},
            {"transitions": ((0, 1), (1, 0))},
            {"policy": (1,)},
            {"rewards": (1,)},
            {"value": float("inf")},
        ):
            with self.assertRaises(ValueError):
                single(replace(LAST, **fields))
        for values in ((-1, 2), (), (0, 0)):
            with self.assertRaises(ValueError):
                normalize(values)
        for cuts in ((0.5,), (1, 0), (-1, 1), ()):
            with self.assertRaises(ValueError):
                cdf_grid(cuts, 2)
        with self.assertRaises(ValueError):
            audit(((),), (0,))
        self.assertEqual(audit((), (0,)), (Interval(0, 0),))


if __name__ == "__main__":
    unittest.main()
