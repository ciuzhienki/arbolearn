"""Check early stops, signal order, caps, costs, and risk without measured records."""

import unittest
from collections import Counter
from dataclasses import replace

import review
from allocation import Prefix, assignments
from evidence import upper
from records import BUDGETS, CAPS, Game, Readout, schedule, trace

POINT = Readout(0, 16, 17, 120, 20, False, 2, (0, 10))


class Endgame(unittest.TestCase):
    def test_priority_and_unfinished_quota(self):
        group = [Prefix(0, POINT, 2, 7 - i) for i in range(8)]
        group[7] = Prefix(0, POINT, 3, 0)
        group[6] = Prefix(1, POINT, 2, 1)
        group[5] = Prefix(0, replace(POINT, values=(3, 4)), 2, 2)
        choices = assignments(group)
        self.assertEqual(choices["prefix"], {7, 6, 5, 0})
        self.assertEqual(choices["legal"], {7, 0, 1, 2})
        self.assertEqual(choices["shuffle"], {7, 6, 5, 4})
        self.assertLess(
            Prefix(0, replace(POINT, values=()), 2, 1).priority(), group[7].priority()
        )
        for active in (0, 1, 3):
            for i in range(8):
                group[i] = replace(group[i], middle=replace(POINT, solved=i >= active))
            for slots in assignments(group).values():
                self.assertEqual(slots, set(range(active)))

    def test_charge_once_and_expire_after_proof(self):
        lines = [
            "D 32 0 8 P 8 9 40 2 50 1:4 2:4",
            "D 32 0 16 S 12 12 58 1 60 1:7:1000000 2:5:0",
        ]
        cost = Counter()

        def read(records):
            return dict(
                trace(iter(records), 32, 0, (8, 16, 32, 48), {1: 1, 2: -1}, 9, cost)
            )

        results = read(lines)
        self.assertEqual(results[16], results[48])
        self.assertEqual(
            cost,
            {"searches": 1, "visits": 12, "rows": 12, "plies": 58, "search_ns": 110},
        )
        for change in ("16 B", "16 P", "16 X"):
            with self.assertRaises(ValueError):
                read([lines[0], lines[1].replace("16 S", change)])
        for bad in ("12 12 58 2", "12 14 58 1", "12 12 39 1", "12 12 42 1"):
            with self.assertRaises(ValueError):
                read([lines[0], lines[1].replace("12 12 58 1", bad)])

    def test_share_identical_caps_and_freeze_only_finalists(self):
        self.assertEqual(list(schedule(32, 0, 4)), [(16, (32,)), (2, (32,))])
        self.assertEqual(list(schedule(32, 6, 6)), [(0, (8, 16, 32, 48)), (16, (32,))])

        def load(panel, modes):
            self.assertEqual(modes, (0, 0))
            actions = (1, 1, 0, 0) if panel == "dev" else (0, 1, 1, 1)
            samples = {
                (b, k, b): replace(POINT, action=a)
                for b in BUDGETS
                for k, a in zip(CAPS, actions, strict=True)
            }
            yield 8, [Game({i: int(i == 0) for i in range(7)}, 0, samples)]

        self.assertEqual(review.choose(load)[0], (16, 16))

    def test_risk_and_cost_boundaries(self):
        row = Counter()
        review.count_changes(row, [-2, -2, 0, 1, 2, 0, 0, 0])
        self.assertEqual(
            (row["win_to_loss"], row["bad_pools"], row["worst_drop"]), (2, 1, 2)
        )
        self.assertLess(upper(166, 4096, 0.05 / 20), 0.05)
        self.assertGreater(upper(167, 4096, 0.05 / 20), 0.05)
        for field in review.WORK:
            cost = dict.fromkeys(review.WORK, 100)
            self.assertTrue(review.costs_under(cost | {field: 102}, cost))
            self.assertFalse(review.costs_under(cost | {field: 103}, cost))

    def test_native_and_equal_have_distinct_recommendations(self):
        samples = {(32, 0, t): replace(POINT, visits=t) for t in (8, 16, 32, 48)}
        samples[32, 16, 32] = replace(POINT, visits=32, action=1)
        games = [Game({0: -1, 1: 1}, i, samples) for i in range(8)]
        study = review.Study()
        for panel in review.BLIND:
            study.add(panel, 9, 32, games, 16)
        self.assertEqual(study.cases[9, 32, "native"]["panel"], "blind-a")
        self.assertEqual(study.cases[9, 32, "native"]["slot"], 0)
        self.assertNotIn((9, 32, "equal"), study.cases)
        self.assertEqual(study.gains[9, 32, "native", "blind-a"], [-2])
        self.assertEqual(study.matrix[9, 32, "prefix", "blind-a"]["visits"], 256)


if __name__ == "__main__":
    unittest.main()
