# usage: python3 -BS test_audit.py
"""Offline checks of the layout intervention and statistical decisions."""

import math
import unittest

from audit import (
    CELLS,
    PRIMARY,
    cases,
    check,
    choose,
    compare,
    cost,
    effects,
    tables,
    upper,
)
from reconstruct import Given
from reconstruct import choose as original
from replay import Result


class LayoutTests(unittest.TestCase):
    def test_equivalence_before_exchanging_zones(self):
        for seed in (101, 102):
            trial = list(cases(seed))
            self.assertEqual({case[0] for case in trial}, set(CELLS))
            for label, _, groups, prior, z, stages in trial:
                if z != [0] * 4 + [1] * 4:
                    continue
                self.assertIn(label, ("AE_split", "BE_together"))
                given = Given(groups, prior, set(), ())
                for name, k in (("quarter", 3), ("evidence", 4)):
                    a = choose(groups, prior, z, stages[:48], name == "evidence")
                    self.assertEqual(
                        list(map(int, a)), list(original(given, name, k, stages[:48]))
                    )

    def test_guard_assignment_must_match_record(self):
        case = next(cases(17))
        prefix = case[1].copy()
        prefix[3] = "00001101"
        with self.assertRaisesRegex(ValueError, "zone"):
            check(("\t".join([*prefix, "a", "b"]) + "\n").encode(), case)

    def test_interaction_and_direction(self):
        d = effects(dict(zip(PRIMARY, (4, 1, 3, -1), strict=True)))
        self.assertEqual((d["AE_diff"], d["BE_diff"], d["interaction"]), (3, 4, 7))
        self.assertFalse(compare("AE_split", [0] * 384 + [1] * 384)[0])
        self.assertFalse(compare("AE_together", [-1] * 768)[0])
        ok, out = compare("BE_together", [-1, -1, -3, -3] * 192)
        self.assertTrue(ok)
        self.assertAlmostEqual(float(out.split("\t")[5]), 1 / math.sqrt(766))

    def test_layout_effect_can_pass_without_reversal(self):
        def group(x):
            def result(r):
                return Result(8 * r, 0, 0, (r,) * 8, (0,) * 3)

            return [(result(x + i // 2 % 2), result(0)) for i in range(768)]

        data = {k: group(8) if k.endswith("split") else group(1)[::-1] for k in CELLS}
        self.assertTrue(tables(data)["decisions.tsv"].endswith("1\t0\t1\n"))
        for k in CELLS:
            if k.endswith("together"):
                data[k] = group(-8)[::-1]
        self.assertTrue(tables(data)["decisions.tsv"].endswith("1\t1\t1\n"))

        data["BE_control"] = group(-4)
        self.assertTrue(tables(data)["decisions.tsv"].endswith("1\t1\t0\n"))

    def test_swapped_zones_and_hidden_guard_outcomes(self):
        # After an interception, the best unvisited route is in the other zone.
        groups, prior = tuple(range(8)), (0.5,) * 8
        normal = [0, 0, 0, 0, 1, 1, 1, 1]
        swapped = [0, 0, 1, 1, 1, 1, 0, 0]
        for adaptive in (False, True):

            def picks(z, payment, adaptive=adaptive):
                tape = [(0, (payment,) * 8)] * 2
                return "".join(choose(groups, prior, z, tape, adaptive))

            self.assertEqual(picks(normal, -1), "04")
            self.assertEqual(picks(swapped, -1), "02")
            self.assertEqual(picks(swapped, -2), "01")

    def test_upper_interior(self):
        p = upper(23)
        mass = cumulative = (1 - p) ** 384
        for k in range(23):
            mass *= (384 - k) / (k + 1) * p / (1 - p)
            cumulative += mass
        self.assertAlmostEqual(cumulative, 0.025 / 12)

    def test_shared_setup_and_live_costs(self):
        live = len(CELLS) * 2 * 384
        self.assertEqual(
            cost("x", 1, live).rstrip().split("\t"),
            list(map(str, ("x", 1, 268, live, 3 * live, 8 * live, live // 2))),
        )
        with self.assertRaises(ValueError):
            cost("x", 1, live - 1)

    def test_upper_limit(self):
        self.assertAlmostEqual((1 - upper(0)) ** 384, 0.025 / 12)
        self.assertLess(upper(0), upper(1))
        self.assertEqual(upper(384), 1)


if __name__ == "__main__":
    unittest.main()
