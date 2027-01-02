"""Small independent examples for the slot and payoff audit."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify


class Verify(unittest.TestCase):
    def test_integer_splits_cover_both_solve_orientations(self):
        self.assertTrue(verify.attainable(24, 94, 5, 3))
        self.assertTrue(verify.attainable(24, 94, 3, 5))
        self.assertFalse(verify.attainable(24, 95, 5, 3))
        self.assertFalse(verify.attainable(24, 72, 5, 3))
        self.assertTrue(verify.attainable(24, 72, 3, 3))
        self.assertFalse(verify.attainable(1, 3, 3, 3))

    def test_different_cardinalities_and_duplicate_scans(self):
        support = {
            (0, 0): (2, 1, 2),
            (0, 1): (1, 2, 2),
            (1, 0): (3, 2, 3),
            (1, 1): (1, 1, 1),
        }
        row = SimpleNamespace(
            source="A",
            prior_rows=4,
            prior_slots=8,
            critic_rows=8,
            critic_slots=12,
            short_moves="00x",
            long_moves="10x",
            changed=1,
            pooled_rows=22,
            pooled_slots=54,
            pair_rows=52,
            pair_slots=100,
            robust_rows=120,
            robust_slots=232,
        )
        verify.check_grid(row, support)
        for stage in ("prior", "critic", "pooled", "pair", "robust"):
            edit = stage + "_slots"
            bad = SimpleNamespace(**(vars(row) | {edit: getattr(row, edit) + 1}))
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                verify.check_grid(bad, support)

    def test_guard_criteria_do_not_conflate_mean_and_worst_case(self):
        for old, new, expected in (
            ((3, 10), (7, 12), (True, True, False)),
            ((3, 10), (13, 11), (True, True, True)),
            ((3, 10), (5, 10), (True, False, False)),
            ((3, 10), (10, 3), (False, False, False)),
            ((3, 10), (10, 12), (True, True, False)),
        ):
            self.assertEqual(tuple(verify.decisions(old, new).values()), expected)

    def test_payment_and_dominance_follow_different_sources(self):
        rates = [0.8, 0.2] + [0] * 6
        counts = {"A": [3, 7] + [0] * 6, "B": [10, 12] + [0] * 6}
        row = SimpleNamespace()
        for method in verify.METHODS:
            i = int(method not in ("short", "robust"))
            setattr(row, method + "_moves", str(i) + "0" * 8)
            setattr(row, method + "_j", 9 * rates[i])
        self.assertEqual(verify.check_contracts({"AB": row}, rates, counts), 0)
        row.robust_moves = row.long_moves
        with self.assertRaisesRegex(ValueError, "robust"):
            verify.check_contracts({"AB": row}, rates, counts)
        row.robust_moves = row.short_moves
        row.robust_j = row.long_j
        with self.assertRaisesRegex(ValueError, "payment"):
            verify.check_contracts({"AB": row}, rates, counts)


if __name__ == "__main__":
    unittest.main()
