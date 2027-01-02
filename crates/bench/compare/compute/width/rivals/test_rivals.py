"""Offline checks for balanced ordering, paired arithmetic, and input charging."""

import itertools
import math
import unittest

from review import CASES, ORDERS, interval, parse, schedule, times, validate


class Evidence(unittest.TestCase):
    def test_orders(self):
        neighbors = sorted(pair for seq in ORDERS for pair in itertools.pairwise(seq))
        self.assertEqual(neighbors, list(itertools.permutations("abcd", 2)))
        for position in range(4):
            self.assertEqual(sorted(row[position] for row in ORDERS), list("abcd"))
        for layout in ORDERS:
            ns = [
                str({"a": 4, "b": 1, "c": 8, "d": 2}[name])
                for name in layout + layout[::-1]
            ]
            self.assertEqual(
                times({"layout": layout, "times": ",".join(ns)}), (6, 2, 16, 0.5)
            )

    def test_coverage(self):
        self.assertEqual(interval(list(range(32))), (6, 15.5, 25))
        tail = 2 * sum(math.comb(32, k) for k in range(7)) / 2**32
        self.assertLess(2 * len(CASES) * 3 * tail, 0.05)
        with self.assertRaises(ValueError):
            interval([1] * 31)
        with self.assertRaises(ValueError):
            parse(b"")
        self.assertEqual(len(schedule().splitlines()), 64)

    def test_full_ties(self):
        row = {
            "case": "ties",
            "states": 32,
            "legal": 1024,
            "terms": 1024,
            "sweeps": 263,
            "repeats": 1,
            "observations": 0,
            "values": ",".join(["4024000000000000"] * 32),
            "actions": ",".join(["0"] * 32),
            "tolerance": "3d719799812dea11",
            "residual": "0000000000000000",
            "inspect": 1024,
            "reads": 1024,
            "q": 270336,
            "edges": 270336,
            "times": "1,2,3,4,5,6,7,8",
            "layout": "abdc",
        }
        validate(row)
        for field in ("q", "edges", "inspect", "reads", "sweeps", "legal", "repeats"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate({**row, field: row[field] + 1})


if __name__ == "__main__":
    unittest.main()
