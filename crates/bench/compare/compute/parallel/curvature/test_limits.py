"""Check the two-action curvature construction using exact fractions."""

import unittest
from fractions import Fraction as F
from math import isqrt


def sqrt(x):
    y = F(isqrt(x.numerator), isqrt(x.denominator))
    if y * y != x:
        raise ValueError("This check requires a rational square root.")
    return y


def value(x, y):
    """Return the raw value and the first derivative weight at lambda one."""
    s = sqrt(1 + (x - y) ** 2)
    return (x + y - 1 + s) / 2, (1 + (x - y) / s) / 2


def limit(n, h):
    r, b = value(h, 0)
    a = 1 - b
    return r * (1 - (a / b) ** n) / (b - a)


def exp_bounds(x):
    """Odd and even Taylor polynomials bound exp(-x) for x >= 0."""
    term = total = F(1)
    for k in range(1, 32):
        term *= -x / k
        total += term
    return total, total - term * x / 32


class Limits(unittest.TestCase):
    def test_two_steps_of_the_walk(self):
        h = F(3, 4)
        r, b = value(h, 0)
        a = 1 - b
        self.assertEqual((r, b), (F(1, 2), F(4, 5)))
        x, y = F(1, 4), -F(1, 2)
        self.assertEqual(value(x, y), (0, b))
        self.assertEqual(value(x, y + 2 * h), (h, a))
        self.assertEqual(value(h + h, 2 * h), (2 * h, F(1, 2)))

        def sweep(u):
            return 0, b * u[0] + a * u[2], r + b * u[1] + a * u[2]

        first = (0, h, 2 * h)
        self.assertEqual(sweep(first), (0, F(3, 10), F(7, 5)))
        self.assertEqual(sweep(sweep(first)), (0, F(7, 25), F(51, 50)))
        fixed = (0, F(5, 32), F(25, 32))
        self.assertEqual(sweep(fixed), fixed)
        self.assertEqual(limit(2, h), fixed[-1])

    def test_boundaries(self):
        self.assertEqual(value(0, 0), (0, F(1, 2)))
        self.assertEqual(value(3, 3), (3, F(1, 2)))
        self.assertEqual(limit(1, F(3, 4)), F(5, 8))
        with self.assertRaises(ValueError):
            value(1, 0)

    def test_previous_tangent(self):
        # At the top the input scores differ by -3/4 with h = 1/2.
        h = F(1, 2)
        gap = -F(3, 4)
        raw, z = value(gap, 0)
        self.assertEqual(z, F(1, 5))
        self.assertEqual(raw + z * (h - gap), 0)
        # A common shift on an interior pair preserves the tangent intercept.
        x, y, shift = F(1, 4), -F(1, 2), F(9, 7)
        self.assertEqual(value(x + shift, y + shift), (shift, F(4, 5)))
        # Cancelling both last scores in the input gives a uniform tangent.
        k = F(2, 3)
        self.assertEqual(value(k, -k)[0], F(1, 3))
        raw, z = value(0, 0)
        self.assertEqual(raw + z * k - (1 - z) * k, 0)

    def test_bounded_rewards(self):
        # Last scores (k, -k) with dummy guesses (-k, k), shifted by k.
        k = F(2, 3)
        g, left, right = -k, -2 * k, 0
        self.assertEqual((k + left - g, -k + right - g), (0, 0))
        # The first dummy now pays 4/3 in two equal installments.
        chain = (0, k, k)
        self.assertTrue(all(0 <= x <= 1 for x in chain))
        self.assertEqual(sum(chain), -left)
        intercept, z = value(0, 0)
        first = intercept + z * sum(chain)
        exact, _ = value(sum(chain), 0)
        self.assertEqual(first, -g)
        self.assertEqual(exact - first, F(1, 3))

    def test_sharp_limit(self):
        # Rational steps approach m = 1. Use the stationary solution directly.
        for n in (1, 2, 4, 16, 64, 256):
            v = F(1, 2 * n)
            h = 2 * v / (1 - v * v)
            m, u = n * h, limit(n, h)
            lo, hi = exp_bounds(2 * m)
            self.assertGreater(u - (1 - lo) / 2, 0)
            self.assertLess(u - (1 - hi) / 2, F(1, n))

    def test_quadratic_coefficient(self):
        n = 128
        v = F(1, 2 * n**2)
        h = 2 * v / (1 - v * v)
        m = n * h
        ratio = (m - limit(n, h)) / m**2
        self.assertLess(ratio, 1)
        self.assertGreater(ratio, F(98, 100))


if __name__ == "__main__":
    unittest.main()
