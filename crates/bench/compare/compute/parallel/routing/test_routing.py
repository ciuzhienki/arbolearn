"""Independent low-cost checks with no archive or simulator binary."""

import math
import tempfile
import unittest
from itertools import product
from pathlib import Path

from pooled import LAWS, METHODS, point, pooled, results
from records import ROW, Trace, decode, seed, trials
from review import allocation
from statistics_check import average_labels, cell, interval


class Tests(unittest.TestCase):
    def test_points(self):
        # Two observations per label, including all cross-products.
        for q in [0, 0.25, 0.5, 0.9, 1]:
            first = second = third = 0
            for x, y in product((0, 1), repeat=2):
                p = (q if x else 1 - q) * (q if y else 1 - q)
                first += p * math.exp(x + y)
                second += p * (x + 0.5) * (y + 0.5) * math.e
                third += p * (1 + x + y + 2 * x * y)
            for method, expected in zip(
                ("Mean", "Fixed", "Series"), (first, second, third), strict=True
            ):
                self.assertAlmostEqual(expected, point(q, False, 2, method, 32, 2))

    def test_integrals(self):
        # The linear mean law has a uniform coordinate. Analytic integrals
        # should agree with a midpoint sum using the pointwise weights.
        for law in LAWS[3:]:
            for method in (*METHODS, "Target"):
                z, x = pooled(law, 8, 128, 16, method)
                values = [(j + 0.5) / 4096 for j in range(4096)]
                w = [
                    point(t, law.name == "Exact", 8, method, 128, 16) * math.exp(-4)
                    for t in values
                ]
                self.assertAlmostEqual(
                    x,
                    math.fsum(a * b for a, b in zip(values, w, strict=True))
                    / math.fsum(w),
                    delta=2e-7,
                )
                self.assertAlmostEqual(z, math.fsum(w) / 4096, delta=2e-6)

    def test_order_and_distribution_invariance(self):
        rows = list(results())
        self.assertEqual(len(rows), 300)
        for rate in (2, 8, 16):
            for b in (32, 128, 512, 2048):
                for method in ("Random", "Fixed", "Series"):
                    a, c = [
                        row
                        for row in rows
                        if row[1:4] == (rate, b, method)
                        and row[0] in {"Slope", "Exact"}
                    ]
                    self.assertEqual(a[5:], c[5:])
                    self.assertGreater(a[-2], 0.5)

    def test_pool_weights_and_missing_rows(self):
        a = Trace(0, 0, 0, 0, (0.0,), (1.0,), (1.0,))
        b = a._replace(scores=(1.0,), mass=(3.0,))
        self.assertEqual(average_labels([a, b] * 2048, 0), [0.75] * 256)
        with self.assertRaises(ValueError):
            average_labels([a, b] * 7, 0)

    def test_interval_families(self):
        labels = [[0.61] * 24, [0.51] * 24, [0.49] * 24, [0.55] * 24]
        rows, passed = cell(LAWS[0], 16, labels, 0.6, pooled=False)
        self.assertEqual(len(rows), 9)
        self.assertEqual(passed, (True, True))
        labels[3] = [0.71] * 24
        _, passed = cell(LAWS[0], 16, labels, 0.6, pooled=False)
        self.assertEqual(passed, (False, False))
        self.assertEqual(interval([0] * 12, 360, 2, identical=True), (0,) * 5)
        with self.assertRaises(ArithmeticError):
            interval([0, 1], 360, 2, identical=True)
        self.assertGreater(interval([0] * 12, 360, 2)[4], 0)

    def test_pool_screen_requires_both_conditions(self):
        labels = [[0.61] * 256, [0.51] * 256, [0.489] * 256, [0.55] * 256, [0.55] * 256]
        rows, wins = cell(LAWS[0], 16, labels, 0.6, pooled=True)
        self.assertEqual(len(rows), 4)
        self.assertEqual(wins, METHODS[1:])
        labels[1] = [0.611] * 256
        labels[2] = [0.6] * 256
        _, wins = cell(LAWS[0], 16, labels, 0.6, pooled=True)
        self.assertEqual(wins, METHODS[3:])

    def test_a_route_that_reuses_only_one_label_fails(self):
        with self.assertRaisesRegex(ValueError, "empty proposals"):
            allocation(16, 32, 15 * 4096)
        self.assertEqual(allocation(1, 32, 0), 0.0)
        self.assertEqual(allocation(2, 4, 512), 512.0)

    def test_malformed_trials(self):
        fields = [0, 0, 30, 0, *([1.0, 1.0, 0.5] * 5)]
        self.assertEqual(decode(ROW.pack(*fields), LAWS[0], 32, 2).single, 30)
        for index, value in [
            (0, 3),
            (1, 32),
            (2, 25),
            (3, 1),
            (4, 1.1),
            (5, 16.01),
            (6, float("nan")),
            (17, 2),
        ]:
            invalid = fields.copy()
            invalid[index] = value
            with self.assertRaises(ValueError):
                decode(ROW.pack(*invalid), LAWS[0], 32, 2)
        with self.assertRaisesRegex(ValueError, "missed coordinate"):
            decode(ROW.pack(0, 0, 0, 0, *([0.2, 1.0, 1.0] * 5)), LAWS[3], 32, 32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "requests.bin"
            for data in (b"", b"ROUTES01" + seed().to_bytes(8, "little")):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    list(trials(path))


if __name__ == "__main__":
    unittest.main()
