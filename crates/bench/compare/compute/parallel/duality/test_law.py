"""Exact finite examples for the raw reverse KL value and its tangent."""

import unittest
from fractions import Fraction as F
from itertools import product


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def normalized(weights):
    values = tuple(map(F, weights))
    mass = sum(values)
    return tuple(x / mass for x in values)


def scores(p, pi, z, cost=F(1)):
    return tuple(z - cost * b / x for b, x in zip(p, pi, strict=True))


def slope(p, pi):
    return normalized(x * x / b for x, b in zip(pi, p, strict=True))


def mass(p, q, z, cost=F(1)):
    return sum(cost * b / (z - y) for b, y in zip(p, q, strict=True))


class RawLaw(unittest.TestCase):
    def test_squares_and_eigenvectors(self):
        # Choose nu proportional to p times r squared, avoiding irrational roots.
        p = normalized((2, 3, 5))
        cost, z = F(3, 2), F(-2)
        for odds in ((4, 1, 3), (1, 1, 1), (2, 3, 5), (1, 21, 2)):
            pi = normalized(odds)
            q = scores(p, pi, z, cost)
            value = dot(pi, q)
            self.assertEqual(value, z - cost)
            self.assertEqual(mass(p, q, z, cost), 1)
            right = tuple(x / b for x, b in zip(pi, p, strict=True))
            for i, h in enumerate(right):
                self.assertEqual(q[i] * h + cost * (dot(p, right) - h), value * h)
                self.assertEqual(q[i] * pi[i] + cost * (p[i] - pi[i]), value * pi[i])
            for r in (*product(range(3), repeat=3), right):
                if not any(r):
                    continue
                v = [b * x * x for b, x in zip(p, r, strict=True)]
                a = dot(p, r)
                trial = dot(normalized(v), q) - cost * (1 - a * a / sum(v))
                gap = sum(
                    b * (z - y) * (x - cost * a / (z - y)) ** 2
                    for b, y, x in zip(p, q, r, strict=True)
                ) / sum(v)
                self.assertEqual(value - trial, gap)
                self.assertGreaterEqual(gap, 0)
                self.assertEqual(gap == 0, normalized(v) == slope(p, pi))

    def test_modes_and_affinity_charge(self):
        p, pi = normalized((4, 1)), normalized((3, 2))
        q = scores(p, pi, F(4, 3))
        self.assertEqual(q, (0, F(5, 6)))
        mu = slope(p, pi)
        self.assertEqual(mu, normalized((9, 16)))
        self.assertEqual(dot(pi, q), F(1, 3))
        self.assertEqual(dot(mu, q), F(8, 15))
        self.assertEqual(dot(mu, q) - dot(pi, q), F(1, 5))

    def test_exact_secant_and_old_row_bounds(self):
        p = normalized((2, 3, 5))
        rows = [
            (normalized(r), F(z))
            for r, z in [
                ((2, 3, 5), 0),
                ((2, 3, 5), 9),
                ((1, 1, 1), -1),
                ((4, 17, 2), 2),
                ((23, 2, 1), -3),
                ((1, 11, 25), 0),
            ]
        ]
        saw_crossing = False
        for cost, (pi, z), (post, y) in product((F(1), F(1, 3)), rows, rows):
            q = scores(p, pi, z, cost)
            new = scores(p, post, y, cost)
            d = [b - a for a, b in zip(q, new, strict=True)]
            change = dot(post, new) - dot(pi, q)
            secant = normalized(a * b / w for a, b, w in zip(pi, post, p, strict=True))
            self.assertEqual(change, dot(secant, d))
            mu = slope(p, pi)
            r = [x - dot(mu, d) for x in d]
            h = [z - x for x in q]
            u = [gap - x for gap, x in zip(h, r, strict=True)]
            err = change - dot(mu, d)
            variance = dot(mu, [x * x for x in r])
            gap = dot(
                mu, [(x - change) ** 2 / (y - v) for x, v in zip(d, new, strict=True)]
            )
            self.assertEqual(err, gap)
            self.assertGreaterEqual(err, 0)
            self.assertEqual(err == 0, min(d) == max(d))
            self.assertLessEqual(err, max(r))
            self.assertGreaterEqual(err * max(u), variance)
            self.assertLessEqual(err * min(u), variance)
            self.assertLessEqual(err * (err + min(h) - max(r)), variance)
            saw_crossing |= min(u) <= 0
        self.assertTrue(saw_crossing)

    def test_zero_prior_contact(self):
        # For p = (1, 0), an unrestricted trial with second mass x pays x(Q2-1).
        for top in (0, 1, 2):
            raw = max(0, top - 1)
            pi = (F(1), F(0)) if top <= 1 else (F(1, top), 1 - F(1, top))
            self.assertEqual(dot(pi, (0, top)), raw)
            for i in range(5):
                x = F(i, 4)
                self.assertLessEqual(x * (top - 1), raw)
                if top == 1:
                    self.assertEqual(x * (top - 1), raw)
        for s in (F(1, 2), F(1, 16), F(1, 1024)):
            p = (1 - s * s, s * s)
            pi = (1 - s, s)
            self.assertEqual(scores(p, pi, 1 + s), (0, 1))
            self.assertEqual(slope(p, pi), ((1 - s) / 2, (1 + s) / 2))
            small = s * (1 + s) / 2
            pi = ((1 - s) / 2, (1 + s) / 2)
            self.assertEqual(scores((1 - small, small), pi, 2 + s), (0, 2))
            self.assertEqual(dot(pi, (0, 2)), 1 + s)

    def test_signed_edge_and_fixed_policy(self):
        p = normalized((1, 1))
        pi = normalized((1, 2))
        q = scores(p, pi, F(3, 2))
        self.assertEqual(q, (0, F(3, 4)))
        tangent, actual = dot(p, q), dot(pi, q)
        self.assertLess(-actual, F(-7, 16))
        self.assertGreater(-tangent, F(-7, 16))
        next_pi = normalized((2, 3))
        next_q = scores(p, next_pi, F(5, 4))
        self.assertGreater(dot(pi, next_q), dot(next_pi, next_q))
        self.assertLess(dot(pi, q) - dot(slope(p, pi), q), 0)

    def test_active_cap(self):
        # The cap is the divergence of p from pi. Higher gaps stay at that endpoint.
        p, pi = normalized((1, 1)), normalized((1, 2))
        q = scores(p, pi, F(3, 2))
        self.assertEqual(q, (0, F(3, 4)))
        predicted = dot(pi, q) + dot(slope(p, pi), (0, F(1, 4)))
        self.assertEqual(predicted, F(7, 10))
        self.assertGreater(predicted, dot(pi, (0, 1)))

    def test_range_scaled_penalty(self):
        # Three slots, N = 9. Only the largest score changes.
        p = normalized((315, 696, 13))
        pi = normalized((35, 464, 13))
        q = scores(p, pi, F(9, 8), F(1, 4))
        self.assertEqual(q, (0, F(15, 16), 1))
        self.assertEqual(dot(pi, q), F(7, 8))
        inv_affinity = sum(x * x / b for b, x in zip(p, pi, strict=True))
        derivative = slope(p, pi)[2] + (1 / inv_affinity - 1) / 4
        self.assertEqual(derivative, F(-41, 2936))
        higher = (*q[:2], F(65, 64))
        cost = max(higher) / 4
        candidate = dot(pi, q) + cost
        self.assertGreater(candidate, max(higher))
        self.assertEqual(mass(p, higher, candidate, cost), F(105054365, 105131264))
        self.assertLess(mass(p, higher, candidate, cost), 1)

    def test_no_uniform_curvature(self):
        pi = normalized((1, 1, 2))
        for n in (8, 64, 4096):
            p = normalized((1, 1, n - 2))
            q = scores(p, pi, F(1))
            mu = slope(p, pi)
            self.assertEqual(mu[0], mu[1])
            second = 2 * (mu[0] + mu[1]) / (1 - q[0])
            self.assertEqual(second, F(n - 2, 2))


if __name__ == "__main__":
    unittest.main()
