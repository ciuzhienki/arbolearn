"""Cross-check the exact sign calculation and the price comparison."""

import itertools
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from visibility import cliff_limit, envelope, minimum_pairs, needed, positive


class Visibility(unittest.TestCase):
    def test_strict_sign_matches_enumeration_including_zero_returns(self):
        # Nonzero outcomes can cancel even when every pair saw a difference.
        for down, flat, up in [(0.25, 0.25, 0.5), (0.5, 0.0, 0.5), (0.0, 1.0, 0.0)]:
            mean = up - down
            variance = up + down - mean**2
            for pairs in range(1, 6):
                expected = sum(
                    math.prod((down, flat, up)[d + 1] for d in path)
                    for path in itertools.product((-1, 0, 1), repeat=pairs)
                    if sum(path) > 0
                )
                self.assertAlmostEqual(positive(mean, variance, pairs), expected)
        with self.assertRaises(ValueError):
            positive(0.25, 0.0)

    def test_the_perfect_judge_must_observe_a_difference(self):
        self.assertEqual(minimum_pairs([(1.0, 0.5), (-0.2, 0.5)]), 3)
        self.assertEqual(minimum_pairs([(1.0, 0.5), (-0.125, 0.5)]), 3)
        self.assertIsNone(minimum_pairs([(1.0, 0.5)]))
        self.assertEqual(minimum_pairs([(1.0, 1.0)]), 1)
        self.assertEqual(minimum_pairs([(-1.0, 1.0)]), 0)

    def test_exposure_counts_and_static_mixtures(self):
        self.assertIsNone(needed(0))
        self.assertEqual(needed(1), 1)
        self.assertEqual(needed(0.5), 5)
        points = [(0, 0.0), (1, -1.0), (4, 1.0)]
        self.assertEqual(envelope(points, 2), 0.5)
        self.assertEqual(envelope(points, 9), 1.0)

    def test_cliff_visibility_needs_a_fall_or_a_live_clock_after_the_goal(self):
        self.assertAlmostEqual(cliff_limit(-20, 20), 0.0)
        self.assertAlmostEqual(cliff_limit(-11, 11), 0.9)
        self.assertAlmostEqual(cliff_limit(-20 - 99 * 0.25, 20), 0.25)
        self.assertEqual(cliff_limit(-119, 20), 1.0)


if __name__ == "__main__":
    unittest.main()
