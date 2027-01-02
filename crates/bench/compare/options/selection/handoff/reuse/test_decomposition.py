"""Check the stored observations, the masked decision, and the paired contrasts."""

import unittest
from pathlib import Path

from bench.compare.options.selection.handoff.reuse import decomposition as study
from bench.compare.options.selection.work import table

ROOT = Path(__file__).resolve().parents[7]
ARCHIVE = ROOT / "docs/performance/generalization/option-decomposition"


def case(task, block, cap):
    return next(
        r
        for r in study.read(ARCHIVE / f"{task}.csv")
        if int(r["block"]) == block and int(r["cap"]) == cap
    )


class DecompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = study.read(ARCHIVE / "smoke.csv")
        cls.blocks = study.PARTS["smoke"]

    def reject(self, task, columns, message, both=False):
        rows = [
            r | columns if r["task"] == task and (both or r["cap"] == "1536") else r
            for r in self.rows
        ]
        with self.assertRaisesRegex(ValueError, message):
            study.audit(rows, self.blocks)

    def test_exact_values_and_missing_arms(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            study.audit(self.rows + self.rows[:1], self.blocks)
        with self.assertRaisesRegex(ValueError, "schedule"):
            study.audit(self.rows[1:], self.blocks)
        self.reject("moderate-middle", {"ok_j": "0"}, "fit changed")
        self.reject("moderate-middle", {"ok_j": "0"}, "ok exact return", both=True)
        self.reject("dry-standard", {"c_n": "1"}, "empty fit")
        self.reject("key-visible", {"c_k": "2"}, "absent skill")
        self.reject("key-visible", {"short_pick": "u"}, "unexpected H")

    def test_scores_and_mask_follow_slot_order_in_ties(self):
        for field, value, message in [
            ("h_rank", "ok|k|ko|o|u", "h ranking"),
            ("short_rank", "o|k|u", "short ranking"),
            ("short_pick", "o", "short winner"),
            ("h_pick", "ko", "h winner"),
            ("c_o", "nan", "nonfinite"),
            ("h_base", "inf", "baseline"),
        ]:
            with self.subTest(field=field):
                self.reject("moderate-middle", {field: value}, message)

    def test_costs_and_shared_prefixes(self):
        for field, value, message in [
            ("c_spent", "1537", "budget"),
            ("h_spent", "1216", "budget"),
            ("h_n", "3", "too few rounds"),
            ("h_calls", "20", "prefix bill"),
            ("h_calls", "21", "duration"),
            ("h_n", "23", "same prefix"),
            ("h_base", "0.5", "prefix return"),
        ]:
            with self.subTest(field=field):
                self.reject("moderate-middle", {field: value}, message)

    def test_opposite_components_can_reverse_the_outcome(self):
        row = study.score(case("moderate-open", 1711, 1536))
        self.assertLess(row["sample"], 0)
        self.assertGreater(row["candidate"], 0)
        self.assertGreater(row["total"], 0)
        self.assertAlmostEqual(row["sample"] + row["candidate"], row["total"])
        self.assertEqual(row["j_short"], float(row["k_j"]))
        reversed_lengths = row | {"h_n": "12"}
        result = study.summary({}, [reversed_lengths], [reversed_lengths])
        self.assertEqual(result["h_more"], 1)

    def test_near_ties_only_change_the_sensitivity_readout(self):
        row = study.score(case("slippery-cliff", 1679, 6144))
        self.assertEqual((row["h_pick"], row["near_h"]), ("ok", "k"))
        self.assertGreater(row["total"], 0.06)
        self.assertEqual(row["j_near_h"], row["j_near_c"])

    def test_archive_and_each_derived_table(self):
        keys = study.archive(ARCHIVE, None, False)
        self.assertEqual(len(keys), 2560)
        tables = study.results(keys)
        for name, rows in tables.items():
            table(ARCHIVE / f"{name}.csv", rows, False)
        self.assertFalse(any(r["task"] == "all" for r in tables["contrasts"]))
        for row in tables["summary"]:
            for term, _, _ in study.TERMS:
                total = sum(row[term + "_" + x] for x in ("wins", "ties", "losses"))
                self.assertEqual(row["paired"], total)
        lake = next(
            r
            for r in tables["contrasts"]
            if (r["task"], r["cap"], r["term"], r["part"])
            == ("slippery-large", 6144, "total", "both")
        )
        self.assertLess(lake["omit_min"], 0)
        self.assertGreater(lake["delta"], 0)


if __name__ == "__main__":
    unittest.main()
