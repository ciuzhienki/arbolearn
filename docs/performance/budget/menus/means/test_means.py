"""Regression tests for the archived sampled root measurements."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from hashlib import sha256

import check
from oracle import fold, replay


class Means(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = check.read(check.HERE / "runs.csv")

    def test_full_archive_reproduces_the_summary(self):
        self.assertEqual(
            check.archive(self.rows), (check.HERE / "runs.csv").read_bytes()
        )
        panel = check.verify(self.rows)
        self.assertEqual(len(panel), 75)
        with redirect_stdout(io.StringIO()):
            summary = check.summarize(panel)
        self.assertEqual(summary, (check.HERE / "summary.csv").read_bytes())

    def test_every_original_block_is_recoverable_in_launch_order(self):
        original = io.StringIO()
        out = csv.writer(original)
        out.writerow(check.RAW)
        for row in self.rows:
            for i, ns in enumerate(row[17:]):
                out.writerow([*row[:14], i, ns, *row[14:17]])
        self.assertEqual(
            sha256(original.getvalue().encode()).hexdigest(),
            "d05c5cab89f0c8236bf955a7c090f5fdb9dfb26b3622eb79ed34649d55302c30",
        )

    def test_changed_seed_order_work_or_measurements_fail(self):
        for field, value in [
            ("rank", "2"),
            ("round", "1"),
            ("build", "53"),
            ("repeats", "31"),
            ("visits", "1029"),
            ("digest", "0000000000000000"),
            ("max_abs", "nan"),
            ("order_flips", "1"),
            ("ns5", "0"),
            ("peak_kib", "-"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                row = self.rows[0].copy()
                row[check.PACKED.index(field)] = value
                check.verify([row, *self.rows[1:]])
        with self.assertRaises(ValueError):
            check.verify(self.rows[:-1])
        row = self.rows[0].copy()
        row[-1] = str(int(row[-1]) + 1)
        with self.assertRaises(ValueError):
            check.archive([row, *self.rows[1:]])

    def test_p95_uses_blocks_and_throughput_includes_repeats(self):
        processes = [(100 + i, range(1 + 6 * i, 7 + 6 * i)) for i in range(9)]
        stats, _ = check.metrics(processes, repeats=2, visits=100)
        self.assertEqual(stats, (13.75, 26, 100000 / 13.75, 104, 108))

    def test_latency_ratios_pair_processes_before_taking_the_median(self):
        def observations(times):
            return [(100, [t] * 6) for t in times]

        old, new = observations([1, 10, 100]), observations([10, 10, 101])
        data = check.compare(
            ("tree", "fixed", 2, 1, 1, 1, 2), {53: old, 57: new, 70: new}
        )
        self.assertEqual(data["latency_ratio"], 1.01)

    def test_an_unequal_final_count_can_hide_an_earlier_broken_tie(self):
        xs = [1.0] * 8 + [0.0] * 8
        self.assertNotEqual(fold(xs), fold(xs[::-1]))
        legacy, changes, below = replay("halving", "binary", 2, 16, 3, True)
        self.assertEqual((legacy[3:5], changes, below), ((0, 0), 2, 0))
        _, changes, below = replay("halving", "range", 33, 16, 8, True)
        self.assertEqual((changes, below), (64, 64))


if __name__ == "__main__":
    unittest.main()
