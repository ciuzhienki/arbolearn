"""Finite enumeration and a high precision check with over 46 trillion proposals."""

import unittest
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F
from itertools import product
from math import fsum, isclose, prod

from snis import snis


def brute(prior, v, q, m, mix):
    n = len(prior)
    p = [F(x, sum(prior)) for x in prior]
    w = [a * b for a, b in zip(prior, v, strict=True)]
    target = [F(a, sum(w)) for a in w]
    mean = [F(0)] * n
    mse = cost = F(0)
    for count, r in ((m, 1 - mix), (m + 1, mix)):
        if not r:
            continue
        for draws in product(range(n), repeat=count):
            probability = r * prod(p[i] for i in draws)
            raw = [draws.count(i) * v[i] for i in range(n)]
            label = [F(x, sum(raw)) for x in raw]
            cost += probability * len(set(draws))
            for i, y in enumerate(label):
                mean[i] += probability * y
                mse += probability * (y - target[i]) ** 2
    bias2 = sum((x - y) ** 2 for x, y in zip(mean, target, strict=True))
    gain = sum((x - y) * z for x, y, z in zip(mean, p, q, strict=True)) / 10**9
    return cost, mean, mse, bias2, gain


def rare_reference(v, m):
    # For p=(1-e,e), the first label's absence has probability e**m.
    # At m > 10**13 this term is too small to affect any reported digit.
    with localcontext() as ctx:
        ctx.prec = 80
        e = D("1e-12")
        first = (1 - e).ln()
        miss = D("1e-20")
        exact = int(miss.ln() / first)
        assert exact == m and m > 10**13
        mix = (1 - (miss.ln() - m * first).exp()) / e
        ideal = e * v[1] / ((1 - e) * v[0] + e * v[1])
        bias = mse = D(0)
        for size, rate in ((m, 1 - mix), (m + 1, mix)):
            prob = (size * first).exp()
            for i in range(321):
                freq = D(i * v[1]) / ((size - i) * v[0] + i * v[1])
                bias += rate * prob * (freq - ideal)
                mse += rate * prob * (freq - ideal) ** 2
                prob *= D(size - i) * e / ((i + 1) * (1 - e))
            # All further binomial ratios are below 0.15.
            assert prob < D("1e-120")
        lift = (2 if v[1] > v[0] else -2) * (ideal + bias - e)
        return float(mix), float(2 * bias * bias), float(2 * mse), float(lift)


class Check(unittest.TestCase):
    def test_finite_enumeration(self):
        for p, v, q in (
            ([7, 2, 1], [1, 3, 6], [-500000000, 250000000, 700000000]),
            ([1, 99], [2981, 1], [10**9, -(10**9)]),
            ([1] * 4, [1, 1, 3000, 3000], [-(10**9), -(10**9), 10**9, 10**9]),
            ([1, 3], [5, 5], [-1, 1]),
        ):
            for m, mix in product(range(1, 5), (F(0), F(1, 3), F(2, 5))):
                cost, mean, mse, bias, lift = brute(p, v, q, m, mix)
                result = snis(p, v, q, cost)
                self.assertEqual(result["m"], m)
                self.assertEqual(result["mix"], float(mix))
                self.assertEqual(result["queries"], float(cost))
                for x, y in zip(result["mean"], mean, strict=True):
                    self.assertAlmostEqual(x, float(y), places=13)
                for key, expected in (("mse", mse), ("bias2", bias), ("lift", lift)):
                    self.assertAlmostEqual(result[key], float(expected), places=13)

    def test_large_count(self):
        p = [10**12 - 1, 1]
        for v in ([1, 2981], [2981, 1]):
            q = [10**9 if value > 1 else -(10**9) for value in v]
            result = snis(p, v, q, 2 - F(1, 10**20))
            self.assertFalse(result["dense_limit"])
            check = rare_reference(v, result["m"])
            for key, value in zip(("mix", "bias2", "mse", "lift"), check, strict=True):
                self.assertTrue(
                    isclose(result[key], value, rel_tol=2e-12),
                    (key, result[key], value),
                )

    def test_monotone_lift_and_boundaries(self):
        p = [1, 2, 7]
        v = [3, 3, 11]
        q = [-(10**9), 1, 10**9]
        previous = 0.0
        prior_cost = None
        for m in range(1, 13):
            budget = sum(1 - (1 - F(x, 10)) ** m for x in p)
            result = snis(p, v, q, budget)
            self.assertEqual((result["m"], result["mix"]), (m, 0.0))
            self.assertGreaterEqual(result["lift"], previous)
            if prior_cost is not None:
                half = snis(p, v, q, (prior_cost + budget) / 2)
                self.assertEqual((half["m"], half["mix"]), (m - 1, 0.5))
                self.assertLessEqual(previous, half["lift"])
                self.assertLessEqual(half["lift"], result["lift"])
                self.assertAlmostEqual(half["lift"], (previous + result["lift"]) / 2)
            prior_cost = budget
            previous = result["lift"]
        self.assertGreater(snis(p, v, q, 3)["lift"], previous)

    def test_tiny_two_draw_gain(self):
        result = snis([1, 1], [1, 3], [-(10**9), 10**9], 1 + F(1, 10**20))
        self.assertEqual(result["m"], 1)
        self.assertEqual(result["mix"], 2e-20)
        self.assertEqual(result["lift"], 5e-21)
        self.assertAlmostEqual(result["bias2"], 0.125)
        self.assertAlmostEqual(result["mse"], 0.625)

    def test_vanishing_transform(self):
        # The smallest action contributes under 1e-300 to these references.
        # Its multiplier still sets the integration scale for the other two.
        for m, n in ((1, 302), (2, 320)):
            budget, mean, mse, bias2, lift = brute(
                [1, 1], [1500, 3000], [0, 10**9], m, F(1, 2)
            )
            result = snis(
                [1, 10**n, 10**n], [1, 1500, 3000], [-(10**9), 0, 10**9], budget
            )
            for actual, ref in zip(result["mean"], [0, *mean], strict=True):
                self.assertAlmostEqual(actual, float(ref), places=13)
            for key, ref in (("lift", lift), ("mse", mse), ("bias2", bias2)):
                self.assertAlmostEqual(result[key], float(ref), places=13)

    def test_exact_dyadic_boundary(self):
        p = [10**400] * 2
        result = snis(p, [1, 3], [-(10**9), 10**9], 2 - F(1, 2**4999))
        self.assertEqual((result["m"], result["mix"]), (5000, 0.0))
        self.assertFalse(result["dense_limit"])

    def test_limit_and_singleton(self):
        p = [1, 3]
        result = snis(p, [3, 1], [10**9, -(10**9)], 2.0)
        self.assertIsNone(result["m"])
        self.assertIsNone(result["mix"])
        self.assertTrue(result["dense_limit"])
        self.assertEqual(result["mean"], (0.5, 0.5))
        self.assertEqual(result["lift"], 0.5)
        self.assertEqual(result["mse"], 0.0)
        self.assertEqual(snis([1], [2], [0], 1)["m"], 1)

    def test_wide(self):
        prior = (*range(1, 362), 10**12)
        q = [2 * 10**9 * i // 361 - 10**9 for i in range(362)]
        with localcontext() as ctx:
            ctx.prec = 60
            v = [
                int(((D(4) * x / 10**9).exp() * (1 << 24)).to_integral_value())
                for x in q
            ]
        result = snis(prior, v, q, 362 - F(1, 10**20))
        self.assertEqual(result["m"], 46051704868922)
        self.assertAlmostEqual(fsum(result["mean"]), 1.0, places=13)
        self.assertGreaterEqual(result["mse"], result["bias2"])
        self.assertGreater(result["lift"], 0)

    def test_rejections(self):
        for args in (
            ([0], [1], [0], 1),
            ([1], [1], [10**9 + 1], 1),
            ([1], [1], [], 1),
            ([1, 1], [1, 3001], [0, 1], 1),
            ([1], [1], [0], float("nan")),
            ([1], [1], [0], 2),
            ([1], [1], [0], True),
        ):
            with self.assertRaises(ValueError):
                snis(*args)


if __name__ == "__main__":
    unittest.main()
