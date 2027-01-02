"""Small examples for signed model errors, selection, and archive checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dynamics import load, reduce_pair, share, verify_pair


class Diagnostics(unittest.TestCase):
    old = "000x"
    new = "100x"

    def test_unchanged_rows_can_cancel_while_a_changed_row_matters(self):
        # C's tied maximum must resolve by index even if another state matters more.
        gap = (1.0, 2.0, 1.0)
        states = {2: (-4, 0), 1: (4, 2), 0: (1, -2)}
        row = reduce_pair(self.old, self.new, 2, (gap, states), budget=True)
        self.assertEqual((row["same"], row["same_abs"], row["changed"]), (0, 8, 1))
        self.assertEqual((row["top"], row["delta"]), (1, 4))
        self.assertEqual((row["c_top"], row["c_delta"], row["at_c"]), (0, -2, 1))
        verify_pair(self.old, self.new, 2, row, budget=True)
        mixed = reduce_pair(self.old, self.new, 2, (gap, states), budget=False)
        self.assertFalse({"c_top", "at_c", "c_delta"}.intersection(mixed))

    def test_abstention_and_false_alarm(self):
        for truth, held in [(0, 0), (2, 0), (0, 1)]:
            data = ((0, truth, held), {0: (truth, held)})
            row = reduce_pair(self.old, self.new, truth, data, budget=True)
            self.assertEqual(row["top"], 0 if truth else -1)
            self.assertEqual(row["c_top"], 0 if held else -1)
            self.assertEqual(row["at_c"], 0)
            verify_pair(self.old, self.new, truth, row, budget=True)
        self.assertIsNone(share([0, 0], [0, 0]))
        ratio, se = share([0, 3], [1, 3])
        self.assertEqual(ratio, 0.75)
        self.assertAlmostEqual(se, 0.375)

    def test_bad_totals_terminals_and_inconsistent_rows(self):
        for data in [
            ((1, 3, 0), {}),
            ((1, 2, 3), {0: (1, 1)}),
            ((1, 2, 2), {3: (1, 1)}),
            ((1, 2, 2), {-1: (1, 1)}),
            ((1, 2, 2), {1: (1, float("nan"))}),
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                reduce_pair(self.old, self.new, 2, data, budget=True)
        data = ((1, 2, 3), {0: (1, 2)})
        good = reduce_pair(self.old, self.new, 2, data, budget=True)
        for change in ({"changed": 2}, {"same_abs": -1}, {"top": 3}, {"at_c": -1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_pair(self.old, self.new, 2, good | change, budget=True)
        with self.assertRaises(ValueError):
            verify_pair(self.old, self.old, 2, good, budget=True)

    def test_sparse_rows_are_unique_and_must_follow_the_gap(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "panel.log"
            gap = "gap,Lake,7,mix,1,2,3\n"
            delta = "delta,Lake,7,mix,0,1,2\n"
            for text in (delta, gap + gap, gap + delta + delta):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load(path)


if __name__ == "__main__":
    unittest.main()
