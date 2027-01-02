"""Run offline checks without building Rust or obtaining records."""

import unittest
from fractions import Fraction as F

from cases import advance, decision, lottery, oracle, panel
from review import decode


class TestOracle(unittest.TestCase):
    def test_rounding(self):
        d = F(1, 2**54)
        exact, rounded = lottery(
            (F(1, 2), F(3, 8) - d, F(1, 8) + d), ((0, 1), (0, 1), (1, 0))
        )
        self.assertEqual(exact[0], rounded[0])
        self.assertEqual(exact[1] + d, rounded[1])
        self.assertEqual(sum(exact), 1)
        self.assertEqual(sum(rounded), 1 + d)

    def test_independent_replies(self):
        edges = {0: [(0, 2, 0), (2, 0, 0)], 1: [(1, 0, 1)]}
        values, possible, certain = decision(0, edges)
        self.assertEqual(values, {(1, 0, 1), (2, 0, 0)})
        self.assertEqual(possible, {0, 1})
        self.assertEqual(certain, set())
        self.assertEqual(decision(0, {0: [(2, 0)], 1: [(2, 0)]})[2], {0, 1})

    def test_double_box(self):
        self.assertEqual(advance((4095 ^ 128, (2, 0, 0), 1), 7), (4095, (2, 2, 0), 1))

    def test_false_proof(self):
        case = next(panel())
        info = oracle(case)
        stamp = (0, 0, 32, 1)
        row = ["0", "0", "32", "0", "1", "Solved", "1", "4", "3", "3", "6"] + [
            "0,1 0,1 0,1"
        ]
        self.assertTrue(decode(row, stamp, info, case)["false_proof"])
        row[6] = "0"
        row[11] = "0,0 0,1 0,1"
        self.assertTrue(decode(row, stamp, info, case)["all_out"])
        row[4] = "0"
        with self.assertRaises(ValueError):
            decode(row, stamp, info, case)


if __name__ == "__main__":
    unittest.main()
