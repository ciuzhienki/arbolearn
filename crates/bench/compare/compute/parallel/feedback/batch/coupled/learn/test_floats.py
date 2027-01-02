"""Check rank coverage and sign-preserving support without a model or a build."""
# usage: python3 -BS test_floats.py

import struct
import unittest
from collections import Counter
from fractions import Fraction as F

from floats import MAX, MIN, bits, replay, strategy


class Tiny(unittest.TestCase):
    def test_a_subnormal_interval_beside_a_large_entry(self):
        stats = Counter()
        big, [(h, total, light, ends, _)] = strategy(
            (2**500, 2**499, MIN), 1, False, stats
        )
        self.assertTrue(big)
        self.assertEqual(h, 1)
        self.assertEqual(light[-1], (2, 1))
        self.assertEqual(total, 2**1574 + 2**1573 + 1)
        self.assertEqual(ends[-2:], [total - 1, total])

    def test_stochastic_rounding_straddles_normal_boundary(self):
        normal = 2**-1022
        _, [(h, _, _, _, (low, high, n, d))] = strategy(
            (normal - MIN, normal - MIN, MIN), 2, False, Counter()
        )
        self.assertEqual(h, 2)
        self.assertEqual((bits(low), bits(high)), (2**52 - 1, 2**52))
        self.assertEqual(F(n, d), F(1, 2))

    def test_positive_lottery_precedes_invalid_negative_threshold(self):
        stats = Counter()
        self.assertIsNone(strategy((1.0, 2.0, -MAX, -MIN), 1, True, stats))
        replay(123, 1, True, (1.0, 2.0, -MAX, -MIN), stats)
        self.assertEqual(stats["words"], 0)
        self.assertEqual(stats["rejected"], 1)

    def test_uniform_prefix_and_tail(self):
        for width in (2, 4, 8, 16):
            for weight in range(1, 34):
                ranks = Counter(
                    (a * weight + b) // width
                    for a in range(width)
                    for b in range(weight)
                )
                self.assertEqual(ranks, Counter(dict.fromkeys(range(weight), width)))

    def test_negative_support_when_positive_rounding_changes(self):
        # First six entries of each of the two observed divergences.
        cases = [
            (
                9423821057241190429,
                [
                    0.00039429476743614426,
                    3.502518616165624e-05,
                    0.0008784104499317674,
                    -0.0003559348143161446,
                    -0.0001056864325424668,
                    -4.467290426493488e-05,
                ],
                [
                    0.00039429476743614426,
                    3.5025186161656285e-05,
                    0.0008784104499317677,
                    -0.0003559348143161446,
                    -0.0001056864325424668,
                    -4.467290426493489e-05,
                ],
                [3, 5],
            ),
            (
                15623545388458716862,
                [
                    0.001119085289543393,
                    0.0001441812459734222,
                    2.0901546551286463e-05,
                    -0.00013196259476202805,
                    -0.0001275453154221866,
                    -7.539115454604485e-05,
                ],
                [
                    0.0011190852895433933,
                    0.00014418124597342227,
                    2.0901546551286497e-05,
                    -0.00013196259476202807,
                    -0.0001275453154221865,
                    -7.539115454604488e-05,
                ],
                [3, 4],
            ),
        ]

        def support(seed, values, old):
            encoded = replay(seed, 2, True, values, Counter(), original=old)
            result = struct.unpack("<6d", encoded[40:])
            return [j for j, x in enumerate(result) if x < 0]

        for seed, left, right, expected in cases:
            self.assertNotEqual(support(seed, left, True), support(seed, right, True))
            for inputs in (left, right):
                self.assertEqual(support(seed, inputs, False), expected)

    def test_saturation_uses_an_exact_tie(self):
        _, [(h, total, light, _, _)] = strategy(
            (6.0, 3.0, 1.0, 2.0), 2, True, Counter()
        )
        self.assertEqual(h, 1)
        self.assertEqual(total, 6 * 2**52)
        self.assertEqual([i for i, _ in light], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
