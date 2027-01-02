# usage: python3 -BS test_audit.py
"""Synthetic decisions and inferential limits for matched tuning."""

import math
import unittest
from collections import Counter
from itertools import product

from audit import ERROR, balanced, check, contrast, decisions, upper
from design import HORIZONS, POLICIES, select, tune, variants
from reconstruct import Case, Given
from replay import Result


class MatchedTests(unittest.TestCase):
    def test_tuning_and_tie_order(self):
        cells = variants("develop", 12, {}, {})
        self.assertEqual(len(set(cells)), 63)
        self.assertEqual(Counter(n for n, _ in cells), dict.fromkeys(POLICIES, 9))
        scores = {h: dict.fromkeys(cells, 0) for h in HORIZONS}
        for k in (1, 3, 6):
            scores[12]["target", k] = 1
        scores[48]["quarter", 5] = 10
        choices = tune(scores)
        self.assertEqual(choices[12]["target"], 3)
        self.assertEqual(choices[12]["quarter"], 0)
        self.assertEqual(choices[48]["quarter"], 5)
        self.assertEqual(len(variants("validate", 12, choices, {})), 7)
        totals = {h: dict.fromkeys(POLICIES, 0) for h in HORIZONS}
        totals[12]["half"] = totals[12]["practice"] = 1
        selected = select(totals)
        self.assertEqual(selected, {12: "half", 48: "target"})
        self.assertEqual(len(variants("a", 12, choices, selected)), 5)
        self.assertEqual(len(variants("b", 48, choices, selected)), 4)

    def test_severe_bounds(self):
        self.assertAlmostEqual((1 - upper(0)) ** 384, ERROR)
        self.assertLess(upper(6), 0.05)
        self.assertGreater(upper(7), 0.05)
        self.assertEqual(upper(384), 1)
        with self.assertRaises(ValueError):
            upper(385)

    def test_balance_each_panel(self):
        ids = list(range(768))
        balanced(ids, ids)
        with self.assertRaises(ValueError):
            balanced(ids[384:] + ids[:384], ids)
        with self.assertRaises(ValueError):
            balanced([2, 1, 0] + ids[3:])
        with self.assertRaises(ValueError):
            balanced(list(range(384)) * 2)
        with self.assertRaises(ValueError):
            balanced(list(range(0, 768, 2)) + list(range(1, 768, 2)))

    def test_severe_threshold_and_secondary_margin(self):
        def case(points):
            return Result(8 * points, 0, 0, (points,) * 8, (0,) * 3)

        runs = [(i, {"evidence": case(0), "target": case(0)}) for i in range(768)]
        cond = 12, "move", "steady"
        target = contrast(cond, "target", "target", runs)
        selected = contrast(cond, "selected", "target", runs)
        self.assertTrue(target.endswith("\t1\t1\n"))
        self.assertTrue(selected.endswith("\t0\t1\n"))
        for i in range(14):
            runs[i][1]["target"] = case(12 if i == 0 else 13)
        cells = contrast(cond, "target", "target", runs).rstrip().split("\t")
        self.assertEqual(cells[-6:-4], ["6", "7"])
        self.assertEqual(cells[-1], "0")

    def test_stratified_error_and_panel_failure(self):
        def calculate(points):
            runs = []
            neutral = Result(0, 0, 0, (0,) * 8, (0,) * 3)
            for i, x in enumerate(points):
                value = Result(x * 8, 0, 0, (x,) * 8, (0,) * 3)
                runs.append((i, {"evidence": value, "quarter": neutral}))
            line = contrast((12, "move", "steady"), "quarter", "quarter", runs)
            return line.rstrip().split("\t")

        symmetric = calculate([12, 12, -12, -12] * 192)
        self.assertAlmostEqual(float(symmetric[17]), 1 / math.sqrt(766))
        self.assertLess(float(symmetric[7]), 0)
        mixed = calculate([0] * 384 + [12] * 384)
        self.assertGreater(float(mixed[7]), 0)
        self.assertEqual(mixed[-2], "0")

    def test_cancelling_tapes_do_not_establish_preservation(self):
        a = Result(0, 0, 0, (1, -1) * 4, (0,) * 3)
        b = Result(0, 0, 0, (0,) * 8, (0,) * 3)
        runs = [(i, {"evidence": a, "quarter": b}) for i in range(768)]
        result = contrast((12, "same", "steady"), "quarter", "quarter", runs)
        self.assertTrue(result.endswith("\t0\t1\n"))

    def test_primary_check_blocks_both_settings(self):
        def gates(failure):
            header = "horizon\tmap\tguard\tcomparison\tmean_gate\ttail_gate\n"
            arms = ("quarter", "target", "selected", "practice")
            for h, m, g, c in product(
                HORIZONS, ("same", "move"), ("steady", "change"), arms
            ):
                ok = int((h, m, g, c) != (12, "same", "change", failure))
                header += f"{h}\t{m}\t{g}\t{c}\t1\t{ok}\n"
            return [line[-1] for line in decisions(header).splitlines()[1:]]

        self.assertEqual(gates("quarter"), list("000"))
        self.assertEqual(gates("practice"), list("110"))
        self.assertEqual(gates("selected"), list("101"))
        self.assertEqual(gates(None), list("111"))

    def test_reject_incorrect_plans_and_payments(self):
        menu = [("target", 0)]
        given = Given(tuple(range(8)), (0.5,) * 8, set(), ())
        case = Case(["x"] * 10, given, [(0, (2,) * 8)] * 24, [], 0, 0)
        correct = "48,24,0,72," + "0" * 24
        check([*case.prefix, correct], case, 3, menu)
        for wrong in (correct[:-1] + "1", correct.replace("72", "71")):
            with self.assertRaises(ValueError):
                check([*case.prefix, wrong], case, 3, menu)


if __name__ == "__main__":
    unittest.main()
