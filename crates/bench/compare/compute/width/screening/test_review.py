"""Check the design and analysis without any measurements."""
# usage: python3 -BS test_review.py

import unittest
from collections import Counter
from fractions import Fraction
from itertools import pairwise

import review


class DesignTests(unittest.TestCase):
    def test_rotations_balance_positions_and_adjacent_pairs(self):
        orders = list(review.LAYOUTS)
        orders.extend(x[::-1] for x in review.LAYOUTS)
        for slot in zip(*orders, strict=True):
            self.assertEqual(Counter(slot), Counter("abcde" * 2))
        pairs = Counter((a, b) for order in orders for a, b in pairwise(order))
        self.assertEqual(
            pairs, Counter({(x, y): 2 for x in "abcde" for y in "abcde" if x != y})
        )

    def test_paired_ratios_use_the_reversed_second_half(self):
        ratios, times = review.intervals("abecd", (2, 6, 7, 9, 3, 5, 3, 3, 2, 4))
        self.assertEqual(times, (16, 8))
        self.assertEqual(ratios, (1, Fraction(2, 3), 1, Fraction(5, 3)))
        with self.assertRaisesRegex(ValueError, "nonpositive"):
            review.intervals("abecd", (0,) * 10)
        with self.assertRaises(ValueError):
            review.intervals("abecd", (1,) * 9)

    def test_simultaneous_endpoints_count_groups(self):
        self.assertEqual(review.bounds(list(range(40, 0, -1))), (20.5, 9, 32))
        self.assertLess(review.family_error(), 0.047)
        self.assertGreater(review.family_error(), 0.046)
        with self.assertRaisesRegex(ValueError, "panel size"):
            review.bounds([1] * 39)

    def test_reject_an_early_inspection_or_a_hidden_skip(self):
        row = {
            "states": "1",
            "legal": "4",
            "terms": "4",
            "sweeps": "9",
            "scores": "40",
            "edges": "40",
            "inspect": "4",
            "reads": "4",
            "case": "late",
            "repeats": "16",
            "values": "0" * 16,
            "actions": "0",
            "residual": "0" * 16,
        }
        self.assertEqual(review.checks(row), (40, 40, 4, 48))
        for bad in (
            {"sweeps": "8", "scores": "36", "edges": "36"},
            {"scores": "39", "edges": "39"},
            {"actions": "-,-"},
            {"case": "loose"},
        ):
            with self.subTest(update=bad), self.assertRaises(ValueError):
                review.checks({**row, **bad})


if __name__ == "__main__":
    unittest.main()
