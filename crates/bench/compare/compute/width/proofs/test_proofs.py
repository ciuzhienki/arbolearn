"""Check the branch boundary, matching, proof classes, and registration."""

import itertools
import unittest
from collections import Counter

import review
from review import FIXED, TASKS, decision, forecast, frozen, select, shift


class Rules(unittest.TestCase):
    def test_first_decisive_probe(self):
        self.assertEqual(forecast(2, ""), 64)
        self.assertEqual(forecast(3, "WWW"), 96)
        self.assertEqual(forecast(4, "DWWW"), 96)
        self.assertEqual(forecast(9, "WWLWWDWWW"), 96)
        self.assertEqual(forecast(9, "LLWL"), 64)
        self.assertEqual(forecast(9, "WT"), 64)
        for wrong in ["", "WWWTL", "LLLD", "WWWWWWWW", "WM"]:
            with self.assertRaises(ValueError):
                forecast(9, wrong)

    def test_work_and_bounds(self):
        truth = {1: 1, 2: -1, 3: -1}
        sample = "D 3 64 64 S 8 4 15 1 -1 1 L 1 40 90 1:4:1 2:3:0 3:1:1"
        d = decision(sample, 3, truth, "hex")
        self.assertTrue(d.solved)
        self.assertFalse(d.cert)
        self.assertTrue(
            decision(sample.replace("-1 1 L", "1 1 L"), 3, truth, "hex").cert
        )
        for old, new in [
            ("1:4", "1:3"),
            (" L ", " W "),
            (" 40 ", " 150 "),
            (" L 1", " L 0"),
            (" 15 1", " 15 2"),
        ]:
            with self.assertRaises(ValueError):
                decision(sample.replace(old, new), 3, truth, "hex")

    def test_extend_once(self):
        truth = {1: -1, 2: 1}
        start = "D 2 96 64 P 64 40 89 1 -1 1 - 0 0 90 1:32:1 2:32:1"
        end = "D 2 96 96 S 68 43 92 2 1 1 - 0 0 20 1:32:1 2:36:1"
        prior = decision(start, 2, truth, "9")
        self.assertEqual(decision(end, 2, truth, "9", prior).ns, 110)
        for old, new in [("43", "45"), ("92", "91"), ("32:1 2:36", "31:1 2:37")]:
            with self.assertRaises(ValueError):
                decision(end.replace(old, new), 2, truth, "9", prior)

    def test_shift_only_within_open_equal_width_groups(self):
        def row(m, plan, trace):
            fixed = review.Decision(
                64, 0, 1, False, -1, 1, 64, 60, 200, dict.fromkeys(range(m), 2), {0, 1}
            )
            return {
                "guard": review.replace(fixed, plan=plan, trace=trace),
                "native": fixed,
                "long": review.replace(fixed, plan=96),
            }

        games = [
            row(4, 96, "WWW"),
            row(4, 64, "LT"),
            row(3, 96, "WWW"),
            row(2, 64, ""),
            row(4, 64, "DL"),
        ]
        self.assertEqual(shift("k", games), 3)
        self.assertEqual([g["shift"].plan for g in games], [64, 64, 96, 64, 96])

    def test_selection_freezes_top_two_and_breaks_ties(self):
        matrix = {
            (task, name, panel): Counter(roots=8, utility=score)
            for task in TASKS
            for panel, scores in (("dev", [0, 1, 0]), ("validation", [2, 2, 8]))
            for name, score in zip(FIXED, scores, strict=True)
        }
        winners, _ = select(matrix)
        self.assertEqual(set(winners.values()), {"native"})

    def test_order_balance_and_risk_limit(self):
        *_, jobs = next(frozen.blocks("a", "test"))
        orders = [job[-1] for job in jobs]
        for column in zip(*orders, strict=True):
            self.assertEqual(Counter(column), Counter("01230123"))
        pairs = Counter((a, b) for s in orders for a, b in itertools.pairwise(s))
        self.assertEqual(len(pairs), 12)
        self.assertEqual(set(pairs.values()), {2})
        self.assertLess(review.upper(215, 5120, 0.05 / review.FAMILY), 0.05)
        self.assertGreaterEqual(review.upper(216, 5120, 0.05 / review.FAMILY), 0.05)


if __name__ == "__main__":
    unittest.main()
