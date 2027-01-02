"""Checks for paired replay timings and the original seed controls."""

import csv
import io
import unittest
from contextlib import redirect_stdout

from review import HERE, SIZES, TASKS, check_setup, load, report


class ReplayTiming(unittest.TestCase):
    def setUp(self):
        _, self.losses, _ = load("x86_64")
        with (HERE / "setup-x86_64.csv").open() as src:
            self.rows = list(csv.reader(src))

    def test_six_pairs_per_order_and_wrapped_seeds(self):
        groups = check_setup(self.rows, self.losses)
        for task in TASKS:
            for size in SIZES:
                first = [
                    next(iter(pair))
                    for (name, fits, _), pair in groups.items()
                    if (name, fits) == (task, size)
                ]
                self.assertEqual(first.count("reuse"), 6)
                self.assertEqual(first.count("rebuild"), 6)
        bits = [self.losses["cliff", i] for i in (12, 1, 2, 3)]
        wrapped = next(row for row in self.rows if row[1:4] == ["cliff", "12", "4"])
        self.assertEqual(wrapped[8:], bits)
        wrapped[10] = bits[0]
        with self.assertRaisesRegex(ValueError, "loss bits"):
            check_setup(self.rows, self.losses)

    def test_incomplete_duplicate_and_swapped_rows(self):
        for invalid in (self.rows[:-1], [*self.rows, self.rows[-1]]):
            with self.assertRaises(ValueError):
                check_setup(invalid, self.losses)
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        with self.assertRaisesRegex(ValueError, "order"):
            check_setup(self.rows, self.losses)

    def test_total_must_include_setup_and_training(self):
        self.rows[0][6] = self.rows[0][5]
        with self.assertRaisesRegex(ValueError, "preparation"):
            check_setup(self.rows, self.losses)

    def test_paired_ratios_use_totals(self):
        trials = [
            {"rebuild": a, "reuse": b, "rebuild_setup": 1, "reuse_setup": 1}
            for a, b in [(10, 5), (20, 40), (300, 100)]
        ]
        dest = io.StringIO()
        with redirect_stdout(dest):
            report("host", "task", 2, trials)
        row = dest.getvalue().strip().split("\t")
        self.assertEqual(row[10], "2.00000")
        self.assertEqual(row[-1], "2")


if __name__ == "__main__":
    unittest.main()
