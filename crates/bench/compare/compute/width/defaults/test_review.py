"""Check the inference formulas and empty or duplicated information offline."""

import math
import unittest
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from bounds import BETS, MULTIPLIER, clock, lower, threshold, upper, variance
from guard import PARTNER, coverage, duplicates, partner, seal
from records import CELLS, TEST, TRAIN, Board, Play, decision, deck
from report import gains, harm, metrics
from review import check, inputs, lock

X = Play(1, 1, 1, 2, 32, 0, 32, 23, 0, 1, 2000)
Y = X._replace(action=2, value=-1)


class Review(unittest.TestCase):
    def test_lower(self):
        self.assertEqual(lower([-2] * 300), -2)
        values = [1, 1, 1, 0, -1] * 100
        m = lower(values)

        def product(mean):
            return fmean(math.prod(1 + t * (x - mean) for x in values) for t in BETS)

        self.assertLess(product(m + 1e-5), MULTIPLIER)
        self.assertGreater(product(m), MULTIPLIER)
        dx = gains([[[(X, Y)] * 50] * 2, [[(Y, X)] * 50] * 2])
        self.assertEqual(dx[:4], (100, 0, 0, 0))

    def test_harm_and_power(self):
        self.assertFalse(threshold(0, 146))
        self.assertTrue(threshold(0, 147))
        self.assertEqual(upper(0, 0), "-")
        self.assertEqual(upper(5, 5), 1)
        for k, n in ((0, 147), (8, 1024), (256, 8192)):
            hi = upper(k, n)
            cdf = Fraction(
                sum(math.comb(n, j) * 19 ** (k - j) for j in range(k + 1))
                * 19 ** (n - k),
                20**n,
            )
            self.assertEqual(hi < 0.05, MULTIPLIER * cdf < 1)
            if k < 10:
                x = sum(
                    math.comb(n, j) * hi**j * (1 - hi) ** (n - j) for j in range(k + 1)
                )
                self.assertAlmostEqual(x * MULTIPLIER, 1, places=9)
        pair = [(X, X)] * 500 + [(Y, X)] + [(X._replace(action=3), X)] * 500
        self.assertEqual(harm(pair)[:3], (1001, 501, 1))
        self.assertFalse(harm(pair)[-1])
        self.assertFalse(harm([(X, X)] * 5)[-1])

    def test_cost_covariance(self):
        observations = [30, 24, 19, 20, 50] * 17
        y = [x - fmean(observations) for x in observations]
        for lag in (8, 16):
            direct = sum(
                (1 - abs(i - j) / (lag + 1)) * a * b
                for i, a in enumerate(y)
                for j, b in enumerate(y)
                if abs(i - j) <= lag
            )
            self.assertAlmostEqual(variance(observations, lag), direct, places=7)
        self.assertFalse(clock([[(X, X)] * 64] * 2, 105)[-1])
        pairs = [(X._replace(ns=1700 + i), X) for i in observations]
        self.assertTrue(clock([pairs, pairs], 95)[-1])

    def test_empty_coverage(self):
        z = decision("D 0 0 Z 1 0 0 0 1 0 0 4 20", (0, 0, "Z"), {1: 1, 2: -1})
        self.assertIsNone(coverage(z))
        row = Board(1, 4, 5, {1: 1, 2: -1}, {k: X for k in deck(2, 45, None)})
        row.decisions[0, 0, "Z"] = z
        self.assertEqual(metrics([row, row], CELLS[0], "Z")[4:9], ("-",) * 5)
        groups = {p: [row] for p in TRAIN + TEST}
        _, clean = duplicates(groups, {p: p for p in groups})
        self.assertFalse(clean)

    def test_lock_and_missing(self):
        files, _, _, _ = seal(PARTNER)
        check({**files, "analysis.sha256": lock()})
        with TemporaryDirectory() as root:
            path = Path(root)
            with self.assertRaises(FileNotFoundError):
                inputs(path, True)
            changed = path / "selection.tsv"
            changed.write_bytes(PARTNER.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "mismatch transfer"):
                check({"transfer.tsv": partner(changed)})


if __name__ == "__main__":
    unittest.main()
