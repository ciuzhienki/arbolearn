"""Small offline checks of the displacement, work ledger, and timing gate."""

import math
import unittest
from fractions import Fraction
from itertools import product

from review import CASES, HEADER, bounds, paired, parse, schedule, stable, validate


def example():
    return dict(
        zip(
            HEADER,
            [
                "a",
                "0",
                "7",
                "0",
                "all2",
                "4",
                "abba",
                "0",
                "32",
                "32",
                "64",
                "64",
                "263",
                "0000000000000000",
                "16896",
                "16896",
                "64",
                "64",
            ]
            + [
                ",".join(["0000000000000000"] * 32),
                ",".join(["0"] * 32),
                "10",
                "6",
                "8",
                "12",
                "0",
            ],
            strict=True,
        )
    )


class Checks(unittest.TestCase):
    def test_direction_and_zero(self):
        # Without a zero candidate the fixed action loses the upper-bound test.
        self.assertLess(-2.5 - 1, -3)
        self.assertGreater(-2.5 + max(-1, 0), -3)
        for discount, weight, dx, dy in product(
            [0, Fraction(1, 3), 1], [Fraction(1, 7), 1], [-2, 1], [-3, 0, 2]
        ):
            increment = weight * discount * dx + (1 - weight) * dy
            self.assertLessEqual(
                increment, max(dx, dy, 0) if discount != 1 else max(dx, dy)
            )

    def test_order_interval(self):
        self.assertEqual(bounds(list(reversed(range(1, 33)))), (7, 16.5, 26))
        family = 2 * len(CASES)
        for rank in (7, 8):
            tail = 2 * sum(math.comb(32, k) for k in range(rank)) / 2**32
            self.assertEqual(family * tail < 0.05, rank == 7)

    def test_ledger(self):
        row = example()
        validate(row, "a", 0, 7, 0)
        self.assertEqual(paired(row), (22, 14))
        self.assertEqual(paired(dict(row, layout="baab")), (14, 22))
        for name, value in (
            ("q", "16897"),
            ("inspect", "63"),
            ("edges", "16895"),
            ("seed", "6"),
            ("t0_ns", "0"),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate({**row, name: value}, "a", 0, 7, 0)
        for key in HEADER:
            change = dict(row)
            change[key] += "1"
            self.assertEqual(stable([row]) == stable([change]), key.endswith("_ns"))
        with self.assertRaises(ValueError):
            parse(("\t".join(HEADER) + "\n").encode())

    def test_seeds(self):
        jobs = schedule().splitlines()
        self.assertEqual(len(jobs), 64)
        self.assertEqual(len({job.split()[2] for job in jobs}), 64)


if __name__ == "__main__":
    unittest.main()
