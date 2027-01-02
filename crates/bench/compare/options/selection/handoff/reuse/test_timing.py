"""Check the archived timing panels and reject mismatched validation work."""

import csv
import gzip
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.compare.options.selection.handoff.reuse import timing

ARCHIVE = (
    Path(__file__).resolve().parents[7]
    / "docs/performance/generalization/option-forks/timing"
)


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = gzip.decompress((ARCHIVE / "timing-a.csv.gz").read_bytes())
        cls.rows = list(csv.reader(cls.raw.decode().splitlines()[1:7]))

    def test_pair_before_taking_medians(self):
        clocks = [(1000, 100), (1000, 200), (10, 10), (10, 20), (10, 30), (10, 40)]
        rows = [
            r[:-2] + [str(a), str(b)]
            for r, (a, b) in zip(self.rows, clocks, strict=True)
        ]
        m = timing.sample(rows)
        self.assertEqual((m.ratio, m.first, m.last), (1.5, 2, 1))
        self.assertEqual((m.ns, m.share_ns), (2040, 400))
        stats = timing.summary(
            "a", ("all",) * 4, [m, replace(m, ratio=0.5, ns=100, share_ns=50)]
        )
        self.assertEqual(stats["median"], 1)
        self.assertEqual(stats["total_ratio"], 450 / 2140)
        self.assertEqual(stats["p95"], 1.5)

    def test_repeated_rows_must_match_the_schedule(self):
        for col, bad, message in [
            (5, "3", "repeat index"),
            (6, "true", "order"),
            (7, "213", "work changed"),
            (11, "0", "nanoseconds"),
            (12, "-1", "nanoseconds"),
        ]:
            rows = [r.copy() for r in self.rows]
            rows[2][col] = bad
            with self.subTest(col=col), self.assertRaisesRegex(ValueError, message):
                timing.sample(rows)
        with self.assertRaisesRegex(ValueError, "shape"):
            timing.audit(self.raw.partition(b"\n")[0] + b"\n")

    def test_costs_and_identity_are_both_checked(self):
        for col, bad, message in [
            (3, "5", "menu size"),
            (4, "31", "rounds"),
            (7, "4097", "logical cost"),
            (8, "213", "shared cost"),
            (9, "63", "logical cost"),
            (10, "83", "saved decisions"),
        ]:
            rows = [r.copy() for r in self.rows]
            for r in rows:
                r[col] = bad
            with self.subTest(col=col), self.assertRaisesRegex(ValueError, message):
                timing.sample(rows)
        # Locally plausible bills can still refer to a different workload.
        changed = self.raw.replace(b",212,212,84,84,", b",213,213,84,84,", 6)
        with self.assertRaisesRegex(ValueError, "workload changed"):
            timing.audit(changed)

    def test_a_wider_menu_adds_two_logical_paths_per_round(self):
        data = timing.audit(self.raw)
        task, block, _ = next(k for k in data if k[2] == "h")
        c, h = (data[task, block, menu] for menu in "ch")
        with self.assertRaisesRegex(ValueError, "added paths"):
            timing.expanded(c, replace(h, decisions=c.decisions + 63))
        with self.assertRaisesRegex(ValueError, "added shared work"):
            timing.expanded(c, replace(h, paid=c.paid - 1))

    def test_losses_retain_either_run_and_keep_ties_separate(self):
        m = timing.sample(self.rows)

        def cases(ratios):
            return {i: replace(m, block=i, ratio=r) for i, r in enumerate(ratios)}

        a = cases([1.001, 0.99, 1.2, 1, 1.1])
        b = cases([0.999, 1.01, 1.3, 1, 1])
        losses = timing.losses(a, b)
        self.assertEqual([r["block"] for r in losses], [0, 1, 2, 4])
        self.assertEqual(
            [r["block"] for r in losses if r["ratio_a"] > 1 and r["ratio_b"] > 1],
            [2],
        )

    def test_summary_counts_each_menu_once(self):
        stats, slower = timing.archive(ARCHIVE)
        totals = [r for r in stats if r["task"] == r["menu"] == r["work"] == "all"]
        self.assertEqual(len(totals), 2)
        for r in totals:
            self.assertEqual((r["menus"], r["rounds"], r["paths"]), (713, 22816, 71360))
            self.assertEqual((r["steps"], r["paid"]), (2504353, 1411522))
            self.assertEqual((r["decisions"], r["calls"]), (2158297, 1180522))
            self.assertEqual(r["faster"] + r["ties"] + r["slower"], r["menus"])
            self.assertEqual(
                r["slower"], sum(row["ratio_" + r["run"]] > 1 for row in slower)
            )

    def test_new_clocks_preserve_work_and_round_trip(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "report"
            (root / "timing-a.csv").write_bytes(self.raw)
            b = root / "timing-b.csv"
            b.write_bytes(self.raw)
            with self.assertRaisesRegex(ValueError, "duplicate run"):
                timing.archive(out, root, True)
            lines = self.raw.splitlines(keepends=True)
            lines[1] = lines[1].rsplit(b",", 1)[0] + b",1\n"
            b.write_bytes(b"".join(lines))
            generated = timing.archive(out, root, True)
            self.assertEqual(timing.archive(out), generated)
            self.assertEqual(
                gzip.decompress((out / "timing-b.csv.gz").read_bytes()), b.read_bytes()
            )
            (out / "summary.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "summary.csv mismatch"):
                timing.archive(out)


if __name__ == "__main__":
    unittest.main()
