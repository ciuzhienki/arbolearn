"""Small readout examples with no experiment archive or Rust dependency."""

import math
import unittest
from fractions import Fraction as F

from report import Root, table, winners


class ReadoutTest(unittest.TestCase):
    def test_exact_mode_counterexample(self):
        q = [0, F(5, 8)]
        prior = [F(3, 4), F(1, 4)]
        p = [F(3, 5), F(2, 5)]
        self.assertEqual(
            [x + w / y for x, w, y in zip(q, prior, p, strict=True)], [F(5, 4)] * 2
        )
        self.assertEqual(p.index(max(p)), 0)
        self.assertEqual(winners([3, 1], p), (1, (1,), 1))

    def test_hidden_difference(self):
        # At lambda = 0.25/sqrt(32), adding this Q gap leaves any binary64 normalizer between one half and one unchanged.
        gap = 2**-60 / (0.25 / math.sqrt(32))
        for d in [0.5, 0.6875, math.nextafter(1.0, 0.0), 1.0]:
            self.assertEqual(d + gap, d)
        self.assertEqual(winners([1, 1], [0.5, 0.5]), (0, (0, 1), 2))
        lo = math.nextafter(0.5, 0.0)
        hi = math.nextafter(0.5, 1.0)
        self.assertEqual(winners([1, 1], [lo, hi]), (1, (0, 1), 1))

    def test_support_and_mass(self):
        self.assertEqual(winners([32, 1, 1], [0.0, 0.75, 0.25]), (1, (1,), 1))
        for weights, posterior in [
            ([0, 1], [0.0, 1.0]),
            ([1, 1], [0.2, 0.3]),
            ([1, 2], [math.nan, 0.0]),
        ]:
            with self.assertRaises(ValueError):
                winners(weights, posterior)

    def test_competing_returns(self):
        row = Root(
            "example",
            4,
            32,
            "K1",
            42,
            10,
            (1, 3, 2, 0),
            (1, 1, 1, 1),
            (8, 8, 8, 8),
            (0.375, 0.375, 0.125, 0.125),
            0,
            1,
        )
        header, first, full = table([row]).splitlines()
        self.assertIn("full", full)
        fields = dict(zip(header.split(), first.split(), strict=True))
        self.assertEqual((fields["Q_min_regret"], fields["Q_max_regret"]), ("0", "2"))
        with self.assertRaisesRegex(ValueError, "played action"):
            table([row._replace(action=1)])
        with self.assertRaisesRegex(ValueError, "root visits"):
            table([row._replace(counts=(9, 7, 8, 8))])
        with self.assertRaisesRegex(ValueError, "repeated observation"):
            table([row, row])


if __name__ == "__main__":
    unittest.main()
