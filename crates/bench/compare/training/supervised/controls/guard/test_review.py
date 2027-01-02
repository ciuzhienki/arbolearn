"""Exercise the registered paired gates offline, including a late failure."""

import lzma
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from controls.guard import review as audit


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = lzma.decompress(audit.ARCHIVE.read_bytes())

    def setUp(self):
        self.load_reports()

    def load_reports(self):
        self.meta, self.reports = audit.shared.unpack(self.data)
        self.panel = self.reports["guard"]
        self.trial = self.panel["trials"][0]

    def check(self, status=0):
        audit.check(self.panel, status, audit.workers(self.meta))

    def test_pooled_and_paired_tails_and_worker_order(self):
        reports = audit.restore(self.data)
        groups = audit.shared.group_cases(reports)
        fields = audit.shared.timing(groups["guard", "soft-tiny"])
        self.assertEqual(fields[1], "0.736 / 0.701")
        self.assertEqual(fields[3:5], ["0.927 / 1.004", "12 / 6"])
        rows = list(audit.by_order(reports))
        self.assertEqual(len(rows), 6)
        self.assertEqual(
            {side: n for case, side, _, n in rows if case == "soft-tiny"},
            {"rust": "6 / 0", "reference": "6 / 6"},
        )

    def test_wrong_manifest_or_report(self):
        scripts = self.meta["workers"]["reference"]
        scripts["panel.py"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "controllers"):
            self.check()
        with self.assertRaisesRegex(ValueError, "report bytes"):
            audit.restore(self.data.replace(b"ce-odd", b"ce-new"))

    def test_clock_changes_are_retained(self):
        self.trial["sm_mhz"]["rust"] = [1320, None]
        self.check()
        output = "\n".join(audit.tables(self.reports))
        self.assertIn("1320 to 1755", output)
        self.assertIn("missing × 1", output)

    def test_wrong_configuration_or_measurements(self):
        for change in (
            lambda: self.panel["execution"].update(program_sha256="a" * 64),
            lambda: self.panel["execution"]["packed_columns"].update(rust=1),
            lambda: self.panel["rolling"].update(reference=32),
            lambda: self.trial["build"]["reference"].update(packed_columns=False),
            lambda: self.trial["order"].reverse(),
            lambda: self.trial["times_ns"]["rust"].pop(),
            lambda: self.trial["checks"]["33"]["rust"]["losses"].pop(),
            lambda: self.trial["checks"]["129"]["rust"]["quality"].update(mae=0.0),
            lambda: self.panel["trials"].pop(),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                self.load_reports()
                change()
                with self.assertRaises(ValueError):
                    self.check()

    def test_late_failure_withholds_whole_case_in_both_orders(self):
        row = self.trial["checks"]["129"]
        row["gap"]["params"] = {
            "max_abs": 0.01,
            "first": {
                "index": 0,
                "actual": 0.01,
                "reference": 0.0,
                "abs_difference": 0.01,
                "tolerance": audit.columns.ATOL,
            },
        }
        row["close"] = self.trial["trajectory_match"] = False
        with self.assertRaisesRegex(ValueError, "exit code"):
            self.check()
        self.check(1)
        result = "\n".join(audit.tables(self.reports))
        self.assertIn("mse-wide | 8501 | 129 | params", result)
        self.assertIn("mse-wide | both | withheld", result)
        self.assertEqual(result.count("withheld"), 3)


if __name__ == "__main__":
    unittest.main()
