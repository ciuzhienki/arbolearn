"""Check both signs of the execution bound with fractions and integer roots."""

import unittest
from fractions import Fraction as F
from math import isqrt


def posterior(gap, prior, penalty):
    """Return the action-one probability on the rational examples."""
    if not gap:
        return prior
    square = (gap - penalty) ** 2 + 4 * penalty * prior * gap
    root = F(isqrt(square.numerator), isqrt(square.denominator))
    if root * root != square:
        raise ValueError("The selected scores require an irrational root.")
    return (gap - penalty + root) / (2 * gap)


def enclose(m, n, sign):
    """Enclose n applications of the true branch operator, using monotonicity."""
    scale = 1 << 128
    reward = m * scale // (2 * m + 1)
    low = high = (m + sign) * scale
    for _ in range(n):
        x = low + reward
        low = (x - scale + isqrt(x * x + scale * scale)) // 2
        y = high + reward + 1
        high = (y - scale + isqrt(y * y + scale * scale) + 2) // 2
    return F(low, scale), F(high, scale)


class Limits(unittest.TestCase):
    def test_single_decision(self):
        penalty = F(1, 4)
        for u in (F(1, 2), F(1, 10), F(1, 1000)):
            low = penalty
            high = penalty * (1 + u + u * u)
            width = high - low
            p = posterior(low, u**4, penalty)
            q = posterior(high, u**4, penalty)
            self.assertEqual((p, q), (u**2, u))
            self.assertLessEqual(F(1, 4) + high, F(3, 4))
            positive = high * (q - p) / width
            negative = low * (p - q) / width
            self.assertEqual(positive, (1 - u**3) / (1 + u))
            self.assertEqual(negative, -(1 - u) / (1 + u))
            self.assertLess(positive, 1)
            self.assertGreater(negative, -1)

    def test_bridge_and_execution(self):
        m = 3
        n = isqrt(m**3)
        reward = F(m, 2 * m + 1)
        for sign in (-1, 1):
            # The terminal difference is one. Each forced step adds one.
            tail = m + sign - 1
            actual = 1 + tail
            predicted = m
            errors = [[s * (predicted - actual)] * 2 for s in (0, 1)]
            self.assertEqual(errors[1], [-sign, -sign])
            self.assertTrue(all(max(row) == min(row) for row in errors))
            self.assertEqual(abs(errors[1][0] - errors[0][0]), 1)
            paid = actual
            for _ in range(n):
                gap = reward + predicted
                p = posterior(gap, F(1, 2), 1)
                predicted = p * gap
                paid = p * (reward + paid)
                self.assertEqual(predicted, m)
                self.assertEqual(p, F(2 * m + 1, 2 * m + 2))
            self.assertEqual(paid, m + sign * p**n)

    def test_finite_ratios(self):
        # Each pair lists the magnitudes for the positive and negative errors.
        for m, pair in (
            (3, ("0.410618168", "0.359367950")),
            (100, ("0.968793913", "0.968319254")),
            (400, ("0.987592839", "0.987531726")),
        ):
            n = isqrt(m**3)
            p = F(2 * m + 1, 2 * m + 2)
            c = 1 - F(1, 4 * (m - 1) ** 2)
            self.assertLess(p, c)
            lower = c**n - p**n
            for sign, expected in zip((1, -1), pair, strict=True):
                paid = m + sign * p**n
                a, b = enclose(m, n, sign)
                lo, hi = sorted((sign * (a - paid), sign * (b - paid)))
                self.assertLessEqual(a, b)
                self.assertLess(hi - lo, F(1, 10**28))
                self.assertGreater(lo, lower)
                self.assertLess(hi, 1)
                self.assertEqual(round(lo, 9), F(expected))
                self.assertEqual(round(hi, 9), F(expected))

    def test_strictly_positive_rewards(self):
        # The common shift leaves each policy unchanged after scaling lambda.
        for m in (3, 100, 400):
            reward = F(m, 2 * m + 1)
            for v in (-1, 0, 1, reward):
                changed = F(1, 2) + F(v) / 4
                self.assertTrue(F(1, 4) <= changed <= F(3, 4))
            self.assertEqual(
                posterior((m + reward) / 4, F(1, 2), F(1, 4)),
                posterior(m + reward, F(1, 2), 1),
            )


if __name__ == "__main__":
    unittest.main()
