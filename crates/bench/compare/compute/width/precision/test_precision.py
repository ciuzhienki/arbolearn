"""Small checks for counts, exact prior arithmetic, replay, and clock direction."""

import hashlib
import itertools
import math
import unittest
from pathlib import Path

import allocation as a
import verify
from precision import review


class Precision(unittest.TestCase):
    def test_varying_counts(self):
        self.assertEqual(a.SCALE, 121_550)
        self.assertEqual(a.upper(2, (4, 4, 4, 4)), 2_293_412)
        self.assertEqual(a.risks()[16, 45, 48], 32)
        self.assertEqual(len(a.risks()), 4556)
        for n in a.LEVELS:
            self.assertEqual(a.SCALE % (2 * n + 18), 0)
        # A conversion to sixteen initial trials would incorrectly keep the first offer.
        m = a.menu(2, (4, 3) + (0,) * 30, 0)
        c, v = a.option(m, (8, 15))
        self.assertEqual(c, 1)
        self.assertEqual(v.gain, a.SCALE * 6 // 22)

    def test_bound_and_order(self):
        for n in a.LEVELS:
            k = n * 2
            row = a.menu(n, (k,) * 32, 31)
            self.assertEqual(row.order[:3], (31, 0, 1))
            p = (k + 1) / (k + 2)
            v = 16 * p * (1 - p) / ((k + 3) * (k + 18))
            self.assertEqual(row.score, round(13_500_000 * math.sqrt(2 * v)))
            self.assertEqual(a.option(row, (11, 11))[0], 31)
            self.assertEqual(a.option(row, ())[0], 31)

    def test_budget_and_rotation(self):
        rows = [a.menu(n, (n * 2,) * 32, 2) for n in (2, 8) * 4]
        for target in a.RATES:
            plans = a.placements(rows, 43, target)
            self.assertEqual(sum(plans["save"]), sum(plans["shift"]))
            self.assertLessEqual(sum(plans["save"]), 16)
            for name in (*a.FIXED, "score", "random", "count"):
                self.assertEqual(2 * sum(plans[name]), 32)
        self.assertEqual(sum(a.prefix(rows, 0)), 0)
        self.assertEqual(sum(a.prefix(rows, 50)), 8)
        for k in (8, 12):
            blocks = [verify.order(i, k) for i in range(k)]
            pairs = {(x, y) for row in blocks for x, y in itertools.pairwise(row)}
            self.assertEqual(len(pairs), k * (k - 1))

    def test_hidden_payments(self):
        menus = (a.menu(2, (4,) * 32, 3),) * 8
        left = [(0, 16, 0, 0)] * 8
        right = [(0, 16, 16, 16)] * 8
        self.assertEqual(
            a.settle(menus, (2,) * 8, left), a.settle(menus, (2,) * 8, right)
        )
        self.assertEqual(a.settle(menus, (0,) * 8, left).actions, (3,) * 8)

    def test_clock_blocks(self):
        arm = a.Decision((), (), (), 0, 0, 1000, 0, 0)
        pools = [
            verify.Pool(
                "blind-a",
                i,
                (),
                (),
                0,
                0,
                0,
                {"score": arm, "w2": arm._replace(ns=2000 + i)},
            )
            for i in range(120)
        ]
        record = review.timing("blind-a", pools, "w2")
        self.assertEqual(record[3], 10)
        self.assertAlmostEqual(record[4], 1.0595)
        self.assertGreater(record[5], 0)
        with self.assertRaisesRegex(ValueError, "incomplete timing"):
            review.timing("blind-a", pools[:-1], "w2")

    def test_risk_limit_and_missing_data(self):
        upper = verify.prior.prior.upper
        self.assertLess(upper(177, 4224, 0.05 / 6), 0.05)
        self.assertGreater(upper(178, 4224, 0.05 / 6), 0.05)
        with self.assertRaisesRegex(ValueError, "missing panel"):
            next(verify.read(Path(__file__) / "missing", [], 0, hashlib.sha256()))


if __name__ == "__main__":
    unittest.main()
