"""Check tiny allocations, event bounds, and signed regret without any archive."""

import math
import unittest
from decimal import Decimal

from replay import SIZES, UNIT, Case, Decision, allocate, check_seeds, decision, sha
from review import ALPHA, estimate, matrix, risks, upper


def one(value, index=1):
    return Decision(value, index, 0, index, 1, False, 0)


class Tests(unittest.TestCase):
    def test_trace_check_and_tracker(self):
        # After initialization, 16 of 30 draws go to the challenger in a tie.
        self.assertEqual(allocate(["C" * 15, "C" * 17], "E4", 32), (0, 14))
        self.assertEqual(allocate(["C" * 16, "C" * 16], "U14", 32), (0, 0))
        self.assertEqual(allocate(["C" * 16, "A" * 16], "SH", 32), (0, 0))
        with self.assertRaises(ValueError):
            allocate(["A" * 16, "C" * 16], "E4", 32)

    def test_bad_tape_and_late_move(self):
        row = f"D\t32\tE1\t6\t32\t0\t32\t0\tF\t{'C' * 15},{'C' * 17}"
        labels = {6: 1, 3: -1}
        decision(row, "E1:32", labels, {})
        with self.assertRaises(ValueError):
            decision(row, "E1:32", labels, {6: "A"})
        with self.assertRaises(ValueError):
            decision(row.replace("\t6\t", "\t3\t"), "E1:32", labels, {})
        with self.assertRaises(ValueError):
            decision(row, "SH:32", labels, {})

    def test_opening_filters(self):
        with self.assertRaises(ValueError):
            check_seeds(dict.fromkeys(SIZES, sha(b"same")))
        self.assertEqual(UNIT, 182891520000)

    def test_binomial_limit_and_pairing(self):
        for count, size in ((0, 100), (5, 12), (105, 2048), (340, 2048)):
            x = Decimal.from_float(upper(count, size))
            p = sum(
                math.comb(size, i) * x**i * (1 - x) ** (size - i)
                for i in range(count + 1)
            )
            self.assertAlmostEqual(float(p), ALPHA, places=11)
        self.assertEqual(estimate([[1, 3], [2, 2]]), (2.0, 0.5))

    def test_signed_difference_and_worst_case(self):
        roots = []
        for task in ("9", "hex"):
            choices = {("E1", b): one(2) for b in (32, 128)}
            choices.update({("SH", b): one(1) for b in (32, 128)})
            v, mu = {1: 1, 2: -1}, {1: -UNIT, 2: UNIT}
            roots.append(Case("a", task, 0, "", (1, 2), 1, 1, v, mu, choices))
        row = next(matrix("dev", roots, ["SH"]))
        self.assertEqual(row[9:13], [2.0, 0.0, 2.0, -2.0])
        summary, case = list(risks(roots, "E1", ["SH"]))[:2]
        self.assertEqual(summary[5], 1)
        self.assertEqual(case[-4:], [1, 2, 1, -1])


if __name__ == "__main__":
    unittest.main()
