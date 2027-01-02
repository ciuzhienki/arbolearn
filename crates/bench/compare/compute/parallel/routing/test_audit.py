"""Check moments, extrema, dependence, and first-order ratio algebra."""

import unittest
from fractions import Fraction as F
from itertools import product
from math import comb, prod

from audit import (
    HALF,
    NOISE,
    REVERSE,
    SCARCE,
    Label,
    bands,
    coefficients,
    coin,
    constant,
    exact,
    packets,
    route,
)


def conditional(label, rate, budget, n):
    x = rate * (label.mean() - HALF)
    y = rate**2 * sum(p * (v - HALF) ** 2 for v, p in label.outcomes)
    mean = (1 + x / budget) ** budget
    second = (1 + 2 * x / budget + n * y / budget**2) ** budget
    return x, mean, second


class Slots(unittest.TestCase):
    def test_conditional_moments(self):
        low, high = (a for a, _ in NOISE)
        zero, one = (a for a, _ in bands(constant(F(0)), constant(F(1))))
        skew = Label(F(1), ((F(1, 4), F(1, 3)), (F(3, 4), F(2, 3))))
        for labels in (
            (high,),
            (low, high),
            (zero, one),
            (low, skew, one),
            (low, low, high),
        ):
            n = len(labels)
            b = 4
            for l in (0, 2):
                rows = route(labels, b, l)
                self.assertEqual(sum(rows.values()), 1)
                for i, a in enumerate(labels):
                    x, mean, second = conditional(a, l, b, n)
                    self.assertEqual(sum(p * w[i] for (w, _), p in rows.items()), mean)
                    self.assertEqual(
                        sum(p * w[i] ** 2 for (w, _), p in rows.items()), second
                    )
                    self.assertEqual(
                        sum(
                            (p for (_, mask), p in rows.items() if not mask & (1 << i)),
                            F(0),
                        ),
                        F(n - 1, n) ** b,
                    )
                    for w, mask in rows:
                        if not mask & (1 << i):
                            self.assertEqual(w[i], 1)
                    for j in range(i):
                        z, m, _ = conditional(labels[j], l, b, n)
                        mixed = sum(p * w[i] * w[j] for (w, _), p in rows.items())
                        self.assertEqual(mixed, (1 + (x + z) / b) ** b)
                        self.assertEqual(
                            mixed, mean * m * (1 - x * z / ((b + x) * (b + z))) ** b
                        )
        with self.assertRaises(ValueError):
            route((zero, one), 2, 2)

    def test_variance_with_shared_slots(self):
        # The off-diagonal covariance is an alternating sum of squares.
        law = bands(coin(F(3, 8)), coin(F(7, 8)), F(1, 3))
        b, n, rate = 4, 2, 2
        data = [(p, a.score, *conditional(a, rate, b, n)) for a, p in law]
        z = sum(p * m for p, _, _, m, _ in data)
        nu = sum(p * f * m for p, f, _, m, _ in data) / z
        trials = list(packets(law, b, n, rate))
        for g, mean in ((lambda f: f - nu, F(0)), (lambda _: F(1), F(1))):
            diagonal = sum(p * t * g(f) ** 2 for p, f, _, _, t in data) / z**2 - mean**2
            mixed = sum(
                (-1) ** k
                * comb(b, k)
                * (sum(p * m * g(f) * (x / (b + x)) ** k for p, f, x, m, _ in data) / z)
                ** 2
                for k in range(1, b + 1)
            )
            empirical = sum(
                p
                * (sum(g(a.score) * w for a, w in zip(labels, ws)) / (n * z) - mean)
                ** 2
                for p, labels, ws, _ in trials
            )
            self.assertNotEqual(mixed, 0)
            self.assertEqual(empirical, (diagonal + (n - 1) * mixed) / n)

    def test_reversal(self):
        low = exact(NOISE)
        high = exact(REVERSE)
        self.assertEqual(low.normalized, F(17394758242333, 31071288568320))
        self.assertEqual(high.normalized, F(347096353430131, 730058472000000))
        self.assertEqual(low.pooled, F(65536, 116161))
        self.assertEqual(high.pooled, F(43046721, 84006721))
        self.assertEqual(low.value, F(3, 8) + low.normalized / 8)
        self.assertEqual(high.value, HALF + high.normalized / 40)
        self.assertLess(high.normalized, HALF)
        self.assertGreater(high.pooled, HALF)
        self.assertGreater(low.normalized, HALF)
        self.assertEqual(exact(SCARCE).pooled, F(144, 4519))

    def test_both_noisy(self):
        # Different variances at equal means do not change the pooled law.
        noisy = bands(coin(HALF), ((F(1, 4), HALF), (F(3, 4), HALF)))
        result = exact(noisy)
        self.assertEqual(result.pooled, HALF)
        self.assertGreater(result.normalized, HALF)
        self.assertEqual(result.value, HALF)

    def test_noise_bound(self):
        for b, n, l in ((2, 2, 1), (4, 2, 2), (4, 3, 2)):
            w = (1 - F(l, 8 * b)) ** b
            for p in (F(1, 8), HALF, F(7, 8)):
                law = bands(coin(F(3, 8)), constant(HALF), p)
                lower = p + (1 - w) * p * (1 - p) * F(n - 1, n)
                self.assertGreaterEqual(exact(law, b, n, l).normalized, lower)
        self.assertEqual(exact(NOISE, n=1).normalized, HALF)

    def test_dependence_breaks_product(self):
        # One reused fair coin in two slots. The expected product is 5/4.
        correlated = (F(3, 2) ** 2 + HALF**2) / 2
        independent = conditional(Label(HALF, coin(HALF)), 2, 2, 1)[1]
        self.assertEqual(correlated, F(5, 4))
        self.assertEqual(independent, 1)


def jets(law, rate, c, alpha, beta, functions):
    """Constant and linear coefficients in 1/B of products of raw averages.

    Sample k indices with replacement.

    All are distinct with probability 1-C(k,2)/(cB) to first order.

    Each single collision has probability 1/(cB) to first order.

    All other ties are higher order.

    Distinct indices contribute (1+sum(x_i)/B)^B.

    Use beta at a repeated index and alpha on each singleton in a collision.
    """
    k = len(functions)
    types = range(len(law))
    x = [rate * (label.mean() - HALF) for label, _ in law]
    base = slope = F(0)
    for draw in product(types, repeat=k):
        w = prod(law[i][1] * alpha[i] * f[i] for f, i in zip(functions, draw))
        base += w
        slope -= w * (comb(k, 2) / c + HALF * sum(x[i] for i in draw) ** 2)
    for i in range(k):
        for j in range(i):
            term = (1 / c) * sum(
                law[v][1] * beta[v] * functions[i][v] * functions[j][v] for v in types
            )
            for z, f in enumerate(functions):
                if z not in (i, j):
                    term *= sum(law[v][1] * alpha[v] * f[v] for v in types)
            slope += term
    return base, slope


class FirstOrder(unittest.TestCase):
    def test_collision_probability(self):
        # The initial check used c/B for 1/n and failed. Here c=n/B.
        law = ((Label(HALF, coin(HALF)), F(1)),)
        f = (F(1),)
        # beta-alpha²=1 makes the collision contribution exactly 1/c.
        pair = jets(law, 2, HALF, (F(1),), (F(2),), (f, f))
        self.assertEqual(pair, (1, 2))

    def test_ratio_and_fourth_moments(self):
        # Substitute rational numbers for the exponential terms.
        law = (
            (Label(F(1, 4), coin(F(1, 3))), F(1, 5)),
            (Label(F(1), constant(F(3, 4))), F(3, 10)),
            (Label(F(0), coin(F(1, 10))), HALF),
        )
        for m in (2, 4, 16):
            c = F(1, m)
            alpha = (F(1, 2), F(3), F(1, 3))
            beta = (F(2, 3), F(13), F(1, 5))
            l = 2

            def raw(*scores, l=l, c=c, alpha=alpha, beta=beta):
                return jets(law, l, c, alpha, beta, scores)

            ones = (F(1),) * 3
            f = tuple(a.score for a, _ in law)
            z = raw(ones)[0]
            tau = raw(f)[0] / z
            g = tuple(v - tau for v in f)
            self.assertEqual(raw(g)[0], 0)
            for scores in (ones, f, g):
                mean = raw(scores)[0]
                parts = [raw(*([scores] * k)) for k in range(5)]
                for j in (0, 1):
                    centered = sum(
                        comb(4, k) * (-mean) ** (4 - k) * pair[j]
                        for k, pair in enumerate(parts)
                    )
                    self.assertEqual(centered, 0)
            a = raw(g)[1]
            ad = raw(g, ones)[1] - z * a
            aa = raw(g, g)[1]
            expected = a / z - ad / z**2, aa / z**2
            self.assertEqual(expected, coefficients(law, l, c, alpha, beta))


if __name__ == "__main__":
    unittest.main()
