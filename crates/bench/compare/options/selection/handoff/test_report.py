"""Acceptance checks for the archived skill validation study."""

import unittest
from pathlib import Path

from bench.compare.options.selection.handoff import check, report
from bench.compare.options.selection.work import CAPS, table

ROOT = Path(__file__).resolve().parents[6]
ARCHIVE = ROOT / "docs/performance/generalization/option-handoff"


class HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.smoke = report.read(ARCHIVE / "smoke.csv")
        cls.low, cls.high = [r for r in cls.smoke if r["task"] == "slippery-standard"]

    def test_smoke_has_both_caps_for_every_task(self):
        check.self_check()
        blocks = check.PARTS["smoke"]
        pairs, starts, error = check.audit(self.smoke, blocks)
        self.assertEqual((pairs, starts), (8, 165))
        self.assertLess(error, 1e-9)
        with self.assertRaisesRegex(ValueError, "duplicate case"):
            check.audit(self.smoke + [self.low], blocks)
        with self.assertRaisesRegex(ValueError, "missing"):
            check.audit(self.smoke[1:], blocks)

    def test_impossible_scores_costs_and_choices_are_rejected(self):
        for field, value, message in [
            ("ok_j", "0", "ok exact return"),
            ("k_only", "0", "coverage"),
            ("h_pick", "ok", "h winner"),
            ("f_k", "0.5", "control scores"),
            ("h_work", "1275", "order cost omitted"),
            ("h_ko_used", "1", "ko starts"),
            ("h_ok", "nan", "h score"),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                check.check(self.low | {field: value})
        with self.assertRaisesRegex(ValueError, "d rounds"):
            check.check(self.smoke[0] | {"d_n": "-1"})

    def test_extra_trajectories_cost_at_least_one_decision_per_round(self):
        changed = self.high | {"h_ok_decisions": self.low["h_ok_decisions"]}
        with self.assertRaisesRegex(ValueError, "ok prefix cost"):
            check.growth(self.low, changed)
        changed = self.high | {"h_ok_used": self.low["h_ok_used"]}
        with self.assertRaisesRegex(ValueError, "ok prefix use count"):
            check.growth(self.low, changed)

    def test_sample_leader_can_lose_on_exact_return(self):
        rows = report.read(ARCHIVE / "slippery-cliff.csv")
        row = next(r for r in rows if r["block"] == "1112" and int(r["cap"]) == CAPS[0])
        check.check(row)
        self.assertGreater(float(row["h_ok"]), float(row["h_o"]))
        (case,) = report.changes({}, [report.scored(row)])
        self.assertEqual(
            (case["h_pick"], case["f_pick"], case["c_pick"]), ("ok", "o", "o")
        )
        self.assertAlmostEqual(case["h_minus_c"], -9.3041189342)
        self.assertEqual(case["h_minus_f"], case["h_minus_c"])
        self.assertEqual(case["f_minus_c"], 0)

    def test_archived_contrasts_are_paired_within_task_and_cap(self):
        keys = report.archive(ARCHIVE, None, False)
        results = report.results(keys)
        for name, rows in results.items():
            table(ARCHIVE / f"{name}.csv", rows, False)
        self.assertEqual(len(results["summary"]), 3 * len(report.TASKS) * len(CAPS))
        for row in results["contrasts"]:
            n = 128 if row["part"] == "both" else 64
            self.assertEqual(row["wins"] + row["losses"] + row["ties"], n)
        for row in results["changes"]:
            self.assertAlmostEqual(
                row["h_minus_f"] + row["f_minus_c"], row["h_minus_c"]
            )
        small, large = [r for r in results["costs"] if r["part"] == "both"]
        for row, wins, losses in [(small, 43, 35), (large, 60, 25)]:
            self.assertEqual((row["hc_wins"], row["hc_losses"]), (wins, losses))
            self.assertEqual(row["h_n"], row["f_n"])
            self.assertLess(row["h_n"], row["c_n"])
            self.assertEqual(
                row["h_work"], row["f_work"] + row["h_ok_work"] + row["h_ko_work"]
            )


if __name__ == "__main__":
    unittest.main()
