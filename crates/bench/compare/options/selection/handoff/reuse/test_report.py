"""Acceptance checks for shared simulator prefixes."""

import unittest
from pathlib import Path

from bench.compare.options.selection.handoff.reuse import report
from bench.compare.options.selection.work import table

ROOT = Path(__file__).resolve().parents[7]
ARCHIVE = ROOT / "docs/performance/generalization/option-forks"


class ForkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = report.read(ARCHIVE / "smoke.csv")
        cls.blocks = report.PARTS["smoke"]
        cls.lake = next(r for r in cls.rows if r["task"] == "slippery-large")

    def test_smoke_menus_depend_on_the_fit(self):
        keys, error = report.audit(self.rows, self.blocks)
        self.assertEqual(len(keys), 28)
        self.assertLess(error, 1e-9)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report.audit(self.rows + [self.lake], self.blocks)
        with self.assertRaisesRegex(ValueError, "missing"):
            report.audit([r for r in self.rows if r["menu"] == "c"], self.blocks)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            report.audit(self.rows + [self.rows[0] | {"menu": "h"}], self.blocks)

    def test_impossible_bills_and_choices_are_rejected(self):
        for field, value, message in [
            ("ko_j", "0", "ko exact return"),
            ("size", "5", "menu size"),
            ("original_pick", "ok", "prefix choice"),
            ("fixed", "9", "fixed count"),
            ("extra", "15", "round count"),
            ("spent", "1537", "budget"),
            ("steps", "1344", "budget"),
            ("logical", "1", "logical cost"),
            ("matched_steps", "554", "shared skill in C"),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                rows = [r | {field: value} if r is self.lake else r for r in self.rows]
                report.audit(rows, self.blocks)

    def test_no_extra_rounds_preserve_the_winner_and_the_bill(self):
        row = next(r for r in self.rows if r["task"] == "key-visible")
        with self.assertRaisesRegex(ValueError, "prefix choice"):
            report.schedule([row | {"extra_pick": "u"}], {"u", "o"})
        with self.assertRaisesRegex(ValueError, "shared cost"):
            report.schedule([row | {"spent": "1410"}], {"u", "o"})

    def test_matched_savings_and_reinvestment_have_different_denominators(self):
        c = report.score(self.lake)
        self.assertEqual(c["j_original"], float(c["u_j"]))
        self.assertEqual(c["j_extra"], float(c["o_j"]))
        summary = report.costs([c])
        self.assertEqual(summary["saved_steps"], 1434 - 555)
        self.assertEqual(summary["extra"], 36)
        self.assertEqual(summary["spent"], 1359)
        self.assertEqual(summary["logical"], 3491)

    def test_full_archive_and_paired_transitions(self):
        keys = report.archive(ARCHIVE, None, False)
        self.assertEqual(len(keys), 3300)
        results = report.results(keys)
        for name, rows in results.items():
            table(ARCHIVE / f"{name}.csv", rows, False)
        for row in results["summary"]:
            self.assertEqual(row["task"] == "all", "j_extra" not in row)
            self.assertEqual(row["wins"] + row["ties"] + row["losses"], row["fits"])
        for row in results["shifts"]:
            self.assertEqual(sum(v for k, v in row.items() if "_to_" in k), row["fits"])
        lo, hi = [
            r for r in results["shifts"] if r["part"] == "both" and r["task"] == "all"
        ]
        for row, losses, new in [(lo, 7, 6), (hi, 3, 6)]:
            self.assertEqual(row["fits"], 370)
            self.assertEqual(row["loss_to_loss"], losses)
            self.assertEqual(row["tie_to_loss"] + row["win_to_loss"], new)


if __name__ == "__main__":
    unittest.main()
