"""Exact checks for the mesh error proof and the proposed counterexamples."""

import unittest
from fractions import Fraction as F
from itertools import pairwise
from math import ceil, factorial, isqrt

from mesh import intervals, sample, scan

B = F(1, 8)
DOMAIN = (-B, B)
PENALTY = F(1023, 1024)
# Equal priors give the sharper constant from the binary square root.
C = 2 / PENALTY


def nonlinear(x):
    square = PENALTY**2 + x**2 / 4
    root = F(isqrt(square.numerator), isqrt(square.denominator))
    if root**2 != square:
        raise ValueError("this example needs an exact square root")
    return x / 2, (x + root - PENALTY) / 2


def affine(slope, bias):
    """Realize D with transition probabilities (1 ± slope) / 2."""
    return lambda x: ((1 - slope) * x / 2, bias + (1 + slope) * x / 2)


class TestMesh(unittest.TestCase):
    def test_offset_drift(self):
        self.assertLessEqual(C * 2 * B, 1)
        for n in (1, 2, 4, 8, 16):
            for refine in (True, False):
                xs, levels = scan(
                    [nonlinear] * n, [DOMAIN] * (n + 1), F(0), 2 * B, refine
                )
                self.assertEqual(xs, [F(1, 1024)] * n + [F(0)])
                value_zero = sum(x / 2 for x in xs[1:])
                self.assertEqual(value_zero, F(n - 1, 2048))
                for height, tables in enumerate(levels):
                    cells = 2 ** (height // 2) if refine else 1
                    self.assertEqual(len(tables), n >> height)
                    self.assertTrue(all(len(t.values) == cells + 1 for t in tables))
                total = sum(len(t.values) for level in levels for t in level)
                self.assertLess(total, 5 * n)

    def test_grid_product_is_not_associative(self):
        a = sample(nonlinear, DOMAIN, 2)
        b = sample(affine(F(1, 2), -B / 4), DOMAIN, 2)
        c = sample(affine(F(0), B / 2), DOMAIN, 2)
        left = a.after(b, 2).after(c, 2)
        right = a.after(b.after(c, 2), 2)
        self.assertEqual(left.difference(F(0)), F(1, 4096))
        self.assertEqual(right.difference(F(0)), 0)

    def test_boundary(self):
        row = affine(F(1, 2), F(0))
        table = sample(row, DOMAIN, 2)
        with self.assertRaisesRegex(ValueError, "outside"):
            table(2 * B)
        with self.assertRaisesRegex(ValueError, "output interval"):
            scan([row], [(F(0), F(0)), DOMAIN], F(0), B)
        true = []
        clipped = []
        for x in (2 * B, 4 * B):
            a, b = row(x)
            true.append(b - a)
            clipped.append(table.difference(min(x, B)))
        self.assertEqual(true, [B, 2 * B])
        self.assertEqual(clipped, [B / 2, B / 2])

    def test_endpoints_do_not_certify_a_range(self):
        c = F(1, 1024)
        xs, _ = scan([nonlinear], [(c, c), DOMAIN], F(0), 2 * B)
        self.assertEqual(xs[0], c)
        lo, hi = nonlinear(F(0))
        self.assertEqual(hi - lo, 0)
        self.assertNotEqual(hi - lo, c)

    def test_coherent_leaf_errors(self):
        n, error = 8, F(1, 16)
        k = F(n - 1, n)
        ranges = [(-1, 1)] * (n + 1)
        xs, _ = scan([affine(k, error)] * n, ranges, F(0), B)
        self.assertEqual(xs[0], n * error * (1 - k**n))
        self.assertGreater(xs[0], 3 * error)

    def test_work_at_equal_accuracy(self):
        tolerance = F(1, 100000)
        self.assertGreater(F(16, 3 * 730**2), tolerance)
        self.assertLessEqual(F(16, 3 * 731**2), tolerance)
        u = F(8)
        for _ in range(11):
            lower = sum(u**j / factorial(j) for j in range(5))
            u = F(ceil(10**6 * (u - 1 + 1 / lower)), 10**6)
        self.assertEqual(u, F(26, 10**6))
        self.assertLess(u / 8, tolerance)

    def test_width_scan(self):
        bounds = [(F(i % 3, 32), F(i % 5, 4)) for i in range(16)]
        radii = [B]
        for a, k in reversed(bounds):
            radii.append(a + k * radii[-1])
        self.assertEqual(intervals(bounds, B), [(-r, r) for r in reversed(radii)])
        ranges = intervals([(0, 1)] * 4, F(0))
        xs, _ = scan([nonlinear] * 4, ranges, F(0), B)
        self.assertEqual(xs, [F(0)] * 5)

    def test_state_values_and_signed_slopes(self):
        shift = B / 4
        plus = affine(F(1, 2), -shift / 2)
        minus = affine(F(-1, 2), shift)
        rows = [nonlinear, plus, minus] * 2 + [nonlinear, affine(F(0), F(0))]
        exact = [(F(0), F(0))]
        for row in reversed(rows):
            v, w = exact[-1]
            a, b = row(w - v)
            exact.append((v + a, v + b))
        exact.reverse()
        differences = [b - a for a, b in exact]
        self.assertEqual(differences, [0, 0, shift, 0, 0, shift, 0, 0, 0])
        for h in (B, 2 * B):
            xs, levels = scan(rows, [DOMAIN] * 9, F(0), h)
            errors = [abs(x - y) for x, y in zip(xs, differences, strict=True)]
            self.assertLessEqual(max(errors), 2 * C * h**2 / 3)
            for height, tables in enumerate(levels):
                for i, table in enumerate(tables):
                    start, end = i << height, (i + 1) << height
                    for j, values in enumerate(zip(*table.values, strict=True)):
                        slopes = [
                            (b - a) * (len(values) - 1) / (2 * B)
                            for a, b in pairwise(values)
                        ]
                        self.assertTrue(0 <= slopes[0] <= slopes[-1] <= 1)
                        self.assertEqual(slopes, sorted(slopes))
                        upper = table(differences[end])[j] + exact[end][0]
                        self.assertGreaterEqual(upper, exact[start][j])


if __name__ == "__main__":
    unittest.main()
