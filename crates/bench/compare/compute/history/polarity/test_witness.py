"""Independent sign and tie checks for the complete-row calculation."""

import unittest
from fractions import Fraction as F
from itertools import product
from math import prod

import witness as w


def adjusted(q, y):
    return tuple(
        label - min(max(q) - score, max(y) - label)
        for score, label in zip(q, y, strict=True)
    )


class Witness(unittest.TestCase):
    def test_signed_gap(self):
        for q in product((-1, 0, 1), repeat=2):
            for y in product((-3, 0, 2), repeat=2):
                a, b = adjusted(q, y)
                self.assertEqual(a - b, w.adjust(q[0] - q[1], y[0] - y[1], "full"))
                self.assertEqual(max(a, b), max(y))
                self.assertEqual(w.sign(a - b), w.sign(y[0] - y[1]))

    def test_stale_and_refreshed(self):
        mass = {F(1): F(3, 5), F(-1): F(2, 5)}
        self.assertEqual(w.expected(mass, -1, "raw"), F(1, 5))
        self.assertEqual(w.expected(mass, -1, "full"), F(-1, 5))
        self.assertEqual(w.expected(mass, F(1, 2), "full"), F(1, 2))

    def test_tied_means(self):
        q = (F(1, 4), F(1, 2), F(1, 2))
        first, second = ((F(1, 2), 1, 0), (F(1, 2), 0, 1))
        means = tuple((a + b) / 2 for a, b in zip(first, second, strict=True))
        self.assertEqual(means, (F(1, 2),) * 3)
        pair = adjusted(q, first), adjusted(q, second)
        self.assertEqual(tuple((a + b) / 2 for a, b in zip(*pair, strict=True)), q)

    def test_mirror(self):
        for z in (-1, 1):
            shift = F(3, 80) * z
            means = shift, F(1, 10) + shift, F(1, 10) - shift
            for a, b, mu in zip(
                w.labels(z, w.BETA), w.labels(z, w.MIRROR), means, strict=True
            ):
                for row in (a, b):
                    self.assertEqual(sum(x * p for x, p in row.items()), mu)
                    self.assertEqual(tuple(row[r] + row[-r] for r in w.R), w.W)
                self.assertEqual(sum(a[x] - b[x] for x in w.R), 0)

    def test_finite_hits(self):
        # Directly enumerate short histories with unequal masses and half-credit ties.
        law = {F(-1): F(1, 3), F(0): F(1, 6), F(1, 2): F(1, 2)}
        counts = (1, 2, 3, 4, 5)
        for size, rate in zip(counts, w.hit_rates(law, counts), strict=True):
            expected = sum(
                prod(law[x] for x in row) * F(1 + w.sign(sum(row)), 2)
                for row in product(law, repeat=size)
            )
            self.assertEqual(rate, float(expected))


if __name__ == "__main__":
    unittest.main()
