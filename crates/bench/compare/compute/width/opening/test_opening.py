"""Regression tests using only generated examples and the small protocol."""

import math
import tempfile
import unittest
from pathlib import Path

import review


class Timing(unittest.TestCase):
    def test_protocol(self):
        review.verify(review.HERE, "source.sha256")
        self.assertEqual(review.mix(1), 6238072747940578789)
        self.assertEqual(next(review.design(10000, 14, 512, 1)), [9, 0, 14608, 512])

    def test_randomized_crossover(self):
        for order, values in [(0, [30, 20, 21, 31]), (1, [20, 30, 31, 21])]:
            start = next(
                n for n in range(32) if review.mix(n ^ 0x2019124797131213) & 1 == order
            )
            row = [0, 0, start, 6, order, *values, 0]
            self.assertEqual(review.durations(row), (61, 41))
            row[4] ^= 1
            with self.assertRaisesRegex(ValueError, "order"):
                review.durations(row)
            row[4] ^= 1
            row[5] = 0
            with self.assertRaisesRegex(ValueError, "clock"):
                review.durations(row)

    def test_ranks_and_sign_boundary(self):
        logs = [math.log(i + 1) for i in reversed(range(24))]
        for actual, expected in zip(
            review.interval(logs), (math.sqrt(12 * 13), 7, 18), strict=True
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(review.sign([math.log(0.97)] * 24), (0, 1))
        self.assertEqual(review.sign([-1.0] * 23 + [0.0]), (23, 25 / 2**24))

    def test_incomplete_and_reordered_audit(self):
        rows = [row + [512, 0] for row in review.design(10000, 14, 512, 1)]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audit.tsv"
            path.write_text(review.tab(rows))
            self.assertEqual(
                review.parse(path, "audit", 10000)[1], (7168, 7168, 0, 0, 0)
            )
            for broken in (rows[:-1], rows[::-1], [rows[1], *rows[1:]]):
                path.write_text(review.tab(broken))
                with self.assertRaises(ValueError):
                    review.parse(path, "audit", 10000)

    def test_archive_is_required(self):
        with tempfile.TemporaryDirectory() as temp, self.assertRaises(ValueError):
            review.verify(Path(temp), "records.sha256", exact=True)


if __name__ == "__main__":
    unittest.main()
