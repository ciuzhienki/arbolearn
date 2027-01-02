"""Cheap offline checks for paired timing and the numerical regression."""

import hashlib
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from decode import THREE_TENTHS, decode, window
from plan import jobs, mix, seeds
from review import allowed, check_plan, estimate, tables


def synthetic(case, order, second=THREE_TENTHS):
    seed = next(
        s for s in range(100) if mix(s ^ case ^ 0x2019124797131213) & 1 == order
    )
    values = []
    for i, s in enumerate(seeds(seed, case, 1)):
        a = f"00\t0\t{THREE_TENTHS + 1}\t16\t32\t17"
        b = f"00\t0\t{second}\t16\t32\t17"
        values.append(f"D\t{case}\t{i}\t{s}\t{a}\t{b}")
    header = f"T\tclock\t{seed}\t{case}\t32\t32\t{order}\t10\t20\t30\t40\t0\t0\t32\t0"
    return seed, [header, *values]


def read(seed, lines):
    return window(iter(lines), "clock", seed, 1, 5, hashlib.sha256())


class Tests(unittest.TestCase):
    def test_schedule(self):
        check_plan()
        self.assertEqual(len(list(jobs())), 32)

    def test_windows_follow_the_randomized_order(self):
        for order, ratio in [(0, 2), (1, 0.5)]:
            seed, rows = synthetic(5, order)
            rows[0] = rows[0].replace("\t20\t30\t", "\t40\t60\t")
            self.assertEqual(read(seed, rows).ratio, ratio)

    def test_corrupt_or_incomplete_pairs(self):
        seed, rows = synthetic(5, 0)
        for source in (
            rows[:-1],
            [rows[0], rows[2], rows[1], *rows[3:]],
            [rows[0].replace("\t32\t0", "\t28\t0"), *rows[1:]],
            [rows[0].replace("\t10\t", "\t0\t"), *rows[1:]],
            [*rows[:-1], rows[-1].replace("\t17", "\t19")],
        ):
            with self.assertRaises(ValueError):
                read(seed, source)
        with self.assertRaisesRegex(ValueError, "constant"):
            read(*synthetic(5, 0, THREE_TENTHS - 1))

    def test_offline_review_requires_both_architectures(self):
        with (
            TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "stream set"),
        ):
            tables(Path(folder))
        with self.assertRaises(ValueError):
            decode(b"\n")

    def test_exact_order_statistics_and_cost_limits(self):
        median, low, high = estimate([math.log(x) for x in range(16, 0, -1)])
        self.assertAlmostEqual(median, math.sqrt(72))
        self.assertAlmostEqual(low, 4)
        self.assertAlmostEqual(high, 13)
        rows = [("clock", i, 1.08, 1, 1.15) for i in range(4)]
        rows.extend(
            [("sham", "games", 0.97, 0.8, 1.2), ("clock", "games", 1.0, 1.0, 1.05)]
        )
        self.assertTrue(allowed(rows))
        rows[1] = ("clock", 1, 1.08001, 1, 1.15)
        self.assertFalse(allowed(rows))
        with self.assertRaises(ValueError):
            estimate([1.0] * 15)


if __name__ == "__main__":
    unittest.main()
