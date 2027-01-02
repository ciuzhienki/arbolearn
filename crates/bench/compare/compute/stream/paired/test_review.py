# usage: python3 -BS test_review.py
"""Exercise the pilot on synthetic actions and two terminal outcomes."""

import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import review
import risks
import split


class Pilot(unittest.TestCase):
    def test_missing_or_mismatched_input(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            with self.assertRaisesRegex(ValueError, "missing regular file"):
                split.check(folder)
            (folder / "development.jsonl.xz").write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "different development"):
                split.check(folder)

    def test_half_support_and_tie_order(self):
        legal = [(1, 0), ()]
        win = Counter({(1, 0x3F800000, 0): 1})
        both = [[win, win], []]
        [row] = split.half(legal, both, 2)
        self.assertEqual(row, {0: 1.0, 1: 1.0})
        self.assertEqual(review.winner(row), 1)
        self.assertEqual(review.winner({0: 0.0, 1: 0.5e-10}), 0)
        [row] = split.half(legal, [[win, Counter()], []], 1)
        self.assertEqual(row, {0: 1.0})
        with self.assertRaisesRegex(ValueError, "wrong split"):
            split.half(legal, both, 1)

    def test_selection_can_agree_with_no_estimate(self):
        halves = ([{1: 1.0}], [{0: 0.0, 1: 1.0}])
        sample = split.Sample({1: b"\x01"}, [(1, 3)], halves)
        [v] = review.proposals(sample, b"\x00")
        self.assertEqual(v, (0, True, None, Fraction(4, 3)))

    def test_positive_gap_against_incumbent_only(self):
        halves = ([{0: 0.0, 1: 1.0, 2: 2.0}], [{0: 0.0, 1: 2.0}])
        sample = split.Sample({1: b"\x01"}, [(2, 2, 1)], halves)
        [v] = review.proposals(sample, b"\x00")
        self.assertEqual(v, (0, False, 1.0, 1))

    def test_exchange_preserves_number(self):
        def score(picks):
            self.assertEqual(len(picks), 2)
            return sum(picks), 0.0, int(3 in picks)

        self.assertEqual(review.exchange(range(4), 2, score), (3.0, 0.5, 6))
        self.assertEqual(review.exchange([], 0, lambda _: (0, 0, 0)), (0.0, 0.0, 1))

    def test_severe_union_and_rank_ties(self):
        self.assertEqual(review.difference("inventory", (0, 0), (1, 1))[2], 0)
        self.assertEqual(review.difference("inventory", (1, 0), (1, 2))[2], 1)
        self.assertEqual(review.difference("inventory", (0, 0), (2, 2))[2], 1)
        self.assertEqual(risks.area([(1, 1), (1, 0), (0, 0)]), 0.75)
        self.assertEqual(risks.ranking([[(2, 1)], [(1, 0)]]), (1, 1.0, 0, "na"))


if __name__ == "__main__":
    unittest.main()
