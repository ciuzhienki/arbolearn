"""Check the simultaneous endpoints with synthetic differences and exact fractions."""

import math
import random
import sys
import unittest
from collections import Counter
from fractions import Fraction
from unittest.mock import patch

import paired


def tail(p, k):
    """Expand the binomial CDF directly, independently of the recurrence."""
    a, d = p.as_integer_ratio()
    terms = (math.comb(256, i) * a**i * (d - a) ** (256 - i) for i in range(k + 1))
    return Fraction(sum(terms), d**256)


def samples():
    tiny, huge = math.ulp(0.0), sys.float_info.max
    cases = [
        (1e30, -1e30, 1.0, -0.1, 0.125),
        (tiny, -tiny, tiny, 0.0, tiny),
        (huge, -huge, tiny, 2.0, -3.0),
        (-0.25,),
        (huge,),
        (1.0, 2.0, 7.0, 0.0, -5.0, 3.0, 1.3),
    ]
    rows = [[values[i % len(values)] for i in range(256)] for values in cases]
    rows.extend([[-x for x in rows[-1]], [float(i > 220) for i in range(256)]])
    return rows


def reference(rows, draws):
    """Draw complete lists of indices, store all exact means, then sort."""
    rng = random.Random(453611)
    means = [[] for _ in rows]
    for _ in range(draws):
        ids = [rng.getrandbits(8) for _ in range(256)]
        for row, seq in zip(rows, means, strict=True):
            counts = Counter(row[i] for i in ids)
            seq.append(sum(Fraction(x) * n for x, n in counts.items()) / 256)
    return [(s[67], s[-68]) for s in map(sorted, means)]


class TestPaired(unittest.TestCase):
    def test_upper_limits(self):
        delta = Fraction(sum(32 + 2048 + i for i in range(256)), 2**64)
        target = (Fraction(1, 20) - delta) / 24
        self.assertEqual((paired.COUPLING, paired.ALPHA), (delta, target))
        prev = 0.0
        for count in (0, 1, 31, 128, 254, 255):
            hi = paired.limits(count)
            self.assertGreater(hi, prev)
            self.assertLessEqual(tail(hi, count), target)
            self.assertGreater(tail(math.nextafter(hi, 0.0), count), target)
            prev = hi
        self.assertEqual(paired.limits(256), 1.0)
        for count in (-1, 257, 1.0, True):
            with self.assertRaises(ValueError):
                paired.limits(count)

    def test_shared_draws_and_rounding(self):
        self.assertEqual((paired.DRAWS, paired.RANK), (65_536, 68))
        rows = samples()
        # Keep all 24 comparisons and both rank-68 tails on a small fixture.
        with patch.object(paired, "DRAWS", 271):
            actual = paired.intervals(rows * 3)
        expected = reference(rows, 271) * 3
        for pair, exact in zip(actual, expected, strict=True):
            for value, mean in zip(pair, exact, strict=True):
                self.assertEqual(value, float(mean))
                error = abs(Fraction(value) - mean)
                self.assertLessEqual(error * 2, Fraction(math.ulp(value)))
        self.assertEqual(actual[6], (-actual[5][1], -actual[5][0]))
        self.assertEqual(actual[3], (-0.25, -0.25))

    def test_no_missing_data(self):
        valid = [0.0] * 256
        with self.assertRaises(ValueError):
            paired.intervals([valid] * 23)
        for row in [valid[:-1], valid + [0.0], [math.nan] * 256, [math.inf] * 256]:
            with self.assertRaises(ValueError):
                paired.intervals([valid] * 23 + [row])


if __name__ == "__main__":
    unittest.main()
