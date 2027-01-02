"""Offline checks for the supplementary CPU timing audit."""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import timing


class Tests(unittest.TestCase):
    def test_calibration_once_across_both_blocks(self):
        paths = [
            {"path": "direct", "elapsed": 200, "total": 500},
            {"path": "block", "elapsed": 100, "total": 350},
        ]
        for first in (True, False):
            data = timing.measure(paths, "direct", "block", 100)
            self.assertEqual(data["first"], first)
            self.assertEqual(data["ratio"], 2)
            self.assertEqual(data["charged"], Fraction(3, 2))
            self.assertEqual(data["both"], Fraction(4, 3))
            paths.reverse()

    def test_repeat_direction(self):
        paths = [
            {"path": "cache", "elapsed": 60},
            {"path": "cursor", "elapsed": 99},
            {"path": "repeat", "elapsed": 100},
        ]
        data = timing.measure(paths, "cursor", "cache", 5)
        self.assertEqual(data["repeat"], Fraction(99, 100))
        self.assertEqual(data["charged"], Fraction(104, 65))
        with self.assertRaisesRegex(ValueError, "misplaced repeat"):
            timing.measure(paths[::-1], "cursor", "cache", 5)

    def test_order_and_threshold(self):
        def observation(i):
            paths = [
                {"path": "direct", "elapsed": 21, "total": 42},
                {"path": "block", "elapsed": 20, "total": 40},
            ]
            return timing.measure(paths if i % 2 else paths[::-1], "direct", "block", i)

        rows = list(map(observation, range(32)))
        main, post = timing.estimate(rows)
        self.assertEqual(timing.limits(32, 36), 7)
        self.assertEqual(main["lower"], Fraction(21, 20))
        self.assertEqual(main["faster"], 0)
        self.assertLess(
            post["charged_reference_first"], post["charged_candidate_first"]
        )
        with self.assertRaisesRegex(ValueError, "unbalanced order"):
            timing.estimate([rows[0]] * 32)

    def test_rounding_and_absent_data(self):
        timing.equal({"ratio": "0.3333333"}, "ratio", Fraction(1, 3))
        with self.assertRaises(ValueError):
            timing.equal({"ratio": "0.3333334"}, "ratio", Fraction(1, 3))
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "incomplete"),
        ):
            timing.audit(Path(folder))


if __name__ == "__main__":
    unittest.main()
