"""Boundary cases for the registration using only public examples."""

import unittest
from fractions import Fraction as F

from check import quote
from panels import gate, select
from prices import UNIT, Plan
from tables import contrast, hull


def case(g=95, p=100, h=110, free=120):
    row = {}
    for k, pops, root in (
        (2, free, 20),
        (5, h, 20),
        (8, 120, 20),
        (11, p, 24),
        (14, g, 22),
    ):
        row[k] = [0, 0, 0, root * UNIT, 0, 0, 0, pops]
    return row


class Thresholds(unittest.TestCase):
    def test_revise_only_once(self):
        self.assertTrue(gate([case()] * 32, "develop")["pass"])
        self.assertTrue(gate([case(90, 100, 100, 100)] * 32, "develop")["pass"])
        self.assertFalse(gate([case(91, 100, 100, 100)] * 32, "develop")["pass"])
        weak = [case(96)] * 32
        decision = gate(weak, "develop")
        self.assertEqual(decision["root_change"], "-1/10")
        self.assertEqual(decision["rounded_change"], "0")
        self.assertTrue(decision["revise"])
        self.assertFalse(gate(weak, "transfer")["revise"])
        weak[0][11][3] = 22 * UNIT
        self.assertFalse(gate(weak, "develop")["revise"])
        self.assertFalse(gate([case(h=95)] * 32, "develop")["revise"])

    def test_halves_and_lengths_can_block(self):
        good, bad = case(50), case(95, free=95)
        for rows in ([good, bad] * 16, [good] * 16 + [bad] * 16):
            result = gate(rows, "develop")
            self.assertGreater(F(result["savings"]["Zero"]), F(1, 10))
            self.assertFalse(result["mechanism"])
        with self.assertRaises(ValueError):
            gate([good] * 31, "develop")

    def test_cannot_relax_a_control(self):
        revised = [case(95, 120)] * 32
        self.assertTrue(gate(revised, "transfer")["pass"])
        for previous in ([case(94, 110)] * 32, [case(96, 99)] * 32):
            self.assertFalse(gate(revised, "revisit", previous)["pass"])
        self.assertTrue(gate(revised, "revisit", [case(96, 100)] * 32)["pass"])
        for r in revised:
            r[31] = r[32] = r[33] = case(p=99)[11]
        with self.assertRaises(ValueError):
            gate(revised, "transfer")
        self.assertFalse(gate(revised, "transfer", retained=("P0",))["pass"])
        with self.assertRaises(ValueError):
            gate(revised, "revisit")
        with self.assertRaises(ValueError):
            gate([case()] * 32, "transfer", retained=("F0",))

    def test_total_can_increase_when_the_average_ratio_falls(self):
        short, long = case(50), case(13500, 10000, 20000, 20000)
        long[8][7] = 20000
        result = gate([short, long] * 16, "develop")
        self.assertEqual(result["savings"]["P"], "3/40")
        self.assertTrue(result["added"])
        self.assertFalse(result["engineering"])
        self.assertFalse(result["pass"])
        self.assertFalse(result["revise"])

    def test_old_control_alone_can_block(self):
        previous = case(96, 100)
        previous[8][7] = 94
        first = gate([case()] * 32, "revisit", [previous] * 32)
        self.assertTrue(first["engineering"] and first["improved"])
        self.assertFalse(first["added"] or first["pass"])
        now = [case(50), case(13500, 20000, 20000, 20000)]
        old = [case(60), case(14000, 10000, 20000, 20000)]
        now[1][8][7] = old[1][8][7] = 20000
        second = gate(now * 16, "revisit", old * 16)
        self.assertTrue(second["added"] and second["improved"])
        self.assertFalse(second["engineering"] or second["pass"])

    def test_degenerate_fit(self):
        plan = Plan((0, 0), (((0, (0, 0)),),))
        for rule in ("Iterate", "F", "P", "G"):
            self.assertEqual(quote(plan, rule, 728)[0], (0, 0))
        rows = [{k: [0] * 730 for k in range(22, 28)}]
        choices, summary = select([plan], rows, rows)
        self.assertEqual(set(choices.values()), {0})
        self.assertEqual(summary["G"]["objective_ties"], 729)
        rows[0][22][5] = -1
        self.assertEqual(select([plan], rows, rows)[0]["F"], 4)

    def test_hull_segments(self):
        # Three collinear options on axis zero. The middle point is exposed on axis one.
        plan = Plan((0, 0), (((0, (0, 0)), (2, (2, 1)), (4, (4, 3))),))
        self.assertEqual(hull(plan), 3)

    def test_pair_first(self):
        data = [type("Point", (), {"gain": 7})()] * 32
        result = contrast((data, [1, 2] * 16), (data, [2, 2] * 16), [10] * 32, True)
        self.assertEqual(result["saving"], F(1, 4))
        self.assertEqual(result["se"], 0)


if __name__ == "__main__":
    unittest.main()
