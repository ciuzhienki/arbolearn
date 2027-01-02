# usage: python3 -BS test_collect.py
"""Check small examples without a learner or large files."""

import json
import unittest
from collections import Counter

import calibrate
import cohort
import evidence as e
import measures


class Logged(unittest.TestCase):
    def test_missing_actions_are_masked_by_physical_id(self):
        menus = [[2, 0, 1], []]
        raw = [[4.0, 3.0, 3.0]]
        counts = [(2, 1, 0)]
        self.assertEqual(e.actions(raw, menus[:1], counts, 1), bytes([0]))
        self.assertEqual(e.actions(raw, menus[:1], counts, 0), bytes([2]))
        zero = (1, 0, 0)
        one = (1, e.tape.encoded(1), 0)
        cells = [[[*zero, 2]], [[*one, 1]], []]
        exact = [Counter({zero: 2}), Counter({one: 1}), Counter()]
        window = {"cells": cells, "end": 3}
        kernel, visits = e.model(window, menus, exact)
        self.assertEqual(e.plan(menus, kernel, visits, 1), [1, 0])
        self.assertEqual(e.plan(menus, kernel, visits, 2), [0, 0])
        with self.assertRaisesRegex(ValueError, "different sampled"):
            e.model(window, menus, exact[::-1])
        with self.assertRaisesRegex(ValueError, "empty decision"):
            e.actions(raw, menus[:1], counts, 3)

    def test_repeated_checks_both_actions_only_on_changes(self):
        counts = [(1, 2, 3), (1, 0)]
        self.assertTrue(e.allowed(counts, [0, 0], [0, 0]))
        self.assertFalse(e.allowed(counts, [0, 0], [2, 0]))
        self.assertFalse(e.allowed(counts, [2, 0], [0, 0]))
        self.assertTrue(e.allowed(counts, [2, 0], [1, 0]))
        self.assertEqual(e.choose([1.1e-10, 1.9e-10, 0], 2, [True] * 3), 0)
        self.assertEqual(e.choose([1.1e-10, 1.9e-10, 0], 2, [False, True, True]), 1)
        self.assertEqual(e.choose([1e-10, 1, 0], 2, [True, False, True]), 2)

    def test_unsigned_seeds_have_distinct_adjacent_offsets(self):
        a, b = cohort.shifted("inventory", 1, 2)
        self.assertGreater(a, 2**53)
        self.assertEqual(b - a, 1)
        self.assertEqual(json.loads(cohort.canonical([a, b])), [10**16 + 1, 10**16 + 2])
        self.assertEqual(e.index(iter([0, 2**64 - 1]), 3), 2)

    def test_tuned_grid_includes_singles_and_counts(self):
        scores = dict.fromkeys(calibrate.options(), 0)
        scores["read9/2"] = 1
        groups = calibrate.finalists(scores)
        self.assertEqual(len(scores), 89)
        self.assertEqual(groups["fixed"], ["uniform/1", "ema8/1", "ema4/1"])
        self.assertEqual(groups["grid"][3], "read9/2")
        self.assertEqual(groups["planner"], ["plan/1", "plan/2", "plan/4"])
        self.assertEqual(len(groups["grid"]), 15)

    def test_early_and_late_clocks_share_prefixes(self):
        self.assertEqual(measures.work(1), (2, 24 * 1536, 30, 288, 32, 62, 32, 16))
        row = dict.fromkeys(
            [*measures.PREFIX, *measures.WINDOW, *measures.RAM, "solo_exports"], 10
        )
        row["average_bytes"] = 1_000_000
        measures.validate("lake", [row, row | {"train": 12, "exports": 17}])
        with self.assertRaisesRegex(ValueError, "overlapping prefixes"):
            measures.validate("lake", [row, row | {"train": 1}])


if __name__ == "__main__":
    unittest.main()
