"""Independent finite permutation and list-composition checks."""

import math
import random
import unittest
from fractions import Fraction as F
from itertools import combinations, permutations

from label import anchor, backup, pooled

# isort: split
from records import HIGH, LOW
from simulate import draw


def compose(rows, factors):
    labels = sum(rows, ())
    total = 0
    out = [F(0)] * 4
    for order in permutations(labels):
        for split in combinations(range(1, len(labels)), len(rows) - 1):
            left = F(1, len(rows))
            total += 1
            for j, i in enumerate(order, 1):
                if j in split or j == len(labels):
                    out[i] += left
                    left = F(1, len(rows))
                else:
                    accepted = left * F(factors[i] - 1, 3)
                    out[i] += accepted
                    left -= accepted
    return [v / total for v in out]


def ordered(prior, rows, values):
    out = [F(0)] * len(prior)
    for h, row in enumerate(rows):
        seen = set().union(*(r for j, r in enumerate(rows) if j != h))
        b = sum(prior[i] for i in seen)
        d = sum(prior) - b
        a = sum(prior[i] * values[i] for i in seen)
        other = [i for i in row if i not in seen]
        initial = F(1, len(rows) * math.factorial(len(other)))
        for order in permutations(other):
            left = initial
            pilot = left
            for j, i in enumerate(order, 1):
                m = values[i]
                retained = (
                    left * F((4 * d + b) * (4 - m), 3 * (a + 4 * d))
                    if j < len(order)
                    else F(0)
                )
                add = (left - retained) * F((4 * d + b) * m, 4 * (a + d * m))
                out[i] += add
                pilot -= add
                left = retained
            for i in seen:
                out[i] += pilot * F(prior[i] * values[i], a)
    return out


class BackupTests(unittest.TestCase):
    def test_compositions(self):
        prior = (3, 9, 7, 5)
        for rows in (((2,), (1,)), ((1, 3), (3,), (0,)), ((2, 0, 1), (0,), (3,))):
            m = {0: 1, 1: 3, 2: 4, 3: 2}
            values = compose(rows, m)
            got = pooled(prior, 1, 4, rows, m)
            for i, v in enumerate(values):
                self.assertAlmostEqual(got.get(i, 0.0), float(v), places=14)

    def test_pilot_releases(self):
        rng = random.Random(1841)
        for _ in range(40):
            prior = tuple(rng.randint(1, 10**9) for _ in range(8))
            rows = [
                [rng.randrange(8) for _ in range(rng.randint(1, 5))] for _ in range(4)
            ]
            m = {i: rng.randint(1, 4) for i in set().union(*rows)}
            got = anchor(prior, 1, 4, rows, m)
            ref = ordered(prior, rows, m)
            self.assertEqual(sum(ref), 1)
            for i, v in enumerate(ref):
                self.assertAlmostEqual(got.get(i, 0.0), float(v), places=14)

    def test_conditional_means(self):
        # Integrate an entire geometric subsequence via a scalar renewal.
        p = (F(1, 7), F(2, 7), F(4, 7))
        s = F(1, 4)
        for first in (1, 2, 4):
            x = (F(first, 4), s, F(1))
            b = p[0]
            d = 1 - b
            a = b * x[0]
            g = d + s * b
            q = (1 - s) * d / g
            z = sum(t * v for t, v in zip(p, x, strict=True))
            r = [g * (1 - v) / ((a + d) * (1 - s)) for v in x]
            stay = q * sum(r[i] * p[i] / d for i in (1, 2))
            for i in (1, 2):
                share = g * x[i] / (a + d * x[i])
                self.assertEqual(
                    d / g * p[i] / d * (1 - q * r[i]) * share / (1 - stay),
                    p[i] * x[i] / z,
                )

    def test_extreme(self):
        prior = (1, 1)
        rows = ((0,) * 27, (1,), (1,), (1,))
        plan = draw.Plan((LOW,) * 2, (HIGH,) * 2, rows, (0, 1))
        answers = {0: (LOW, -1.0), 1: (HIGH, 1.0)}
        law, v = backup(plan, prior, LOW, HIGH, answers)
        self.assertGreaterEqual(min(law.values()), 0)
        self.assertLess(abs(v), 1)
        self.assertAlmostEqual(sum(law.values()), 1)
        for sign in (-1.0, 1.0):
            self.assertEqual(
                backup(plan, prior, LOW, HIGH, {0: (LOW, sign), 1: (LOW, sign)})[1],
                sign,
            )
        with self.assertRaises(ValueError):
            backup(plan, (2, 1), LOW, HIGH, answers)
        with self.assertRaises(ValueError):
            backup(plan, prior, LOW, HIGH, {0: (LOW, -2.0), 1: (HIGH, 1.0)})
        with self.assertRaises(KeyError):
            backup(plan, prior, LOW, HIGH, {0: (LOW, 0.0)})

    def test_same_paid_set(self):
        rng = random.Random(230)
        prior = (1, 51, 4, 1, 7, 2)
        for _ in range(50):
            packet = draw.plan(prior, [x * 4 for x in prior], 4, rng)
            scores = {i: rng.randint(1, 4) for i in packet.needs}
            for method in (pooled, anchor):
                law = method(prior, 1, 4, packet.lists, scores)
                self.assertTrue(min(law.values()) >= 0)
                self.assertEqual(tuple(sorted(law)), packet.needs)
                self.assertAlmostEqual(math.fsum(law.values()), 1.0, places=13)


if __name__ == "__main__":
    unittest.main()
