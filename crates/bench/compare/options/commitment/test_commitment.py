"""Independent policy and physical-clock checks for the slot intervention."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import commitment as audit
import slots


class TestAudit(unittest.TestCase):
    def test_an_identical_recommendation_can_remove_a_detour(self):
        # Move right once and replan down before the hole, or keep going.
        lake = "41x" + "2" * 8 + "x" + "2" * 11 + "3"
        value, *rest = audit.evaluate("dry-near", lake, False)
        self.assertEqual(rest, [1, 13, 13, 1])
        self.assertAlmostEqual(value, audit.GAMMA**12)
        self.assertEqual(audit.evaluate("dry-near", lake, True), (0, 0, 2, 1, 1))

    def test_the_cliff_adapter_and_macro_use_distinct_clocks(self):
        labels = ["x"] * 60
        labels[48] = "3"
        labels[0] = "4"
        labels[1:11] = ["2"] * 10
        labels[11] = "1"
        for commit in (False, True):
            value, *rest = audit.evaluate("dry-cliff", "".join(labels), commit)
            self.assertEqual(rest, [-13, 13, 3 if commit else 13, 1])
            self.assertAlmostEqual(value, -sum(audit.GAMMA**i for i in range(13)))

    def test_deadline_terminates_a_nonpaying_loop(self):
        self.assertEqual(audit.evaluate("dry-open", "0" * 24, True), (0, 0, 64, 64, 0))

    def test_two_finalists_can_be_one_command(self):
        # Base-32 digit o denotes bits 3 and 4. Slot 4 copies up here.
        row = {"x_cut": "o", "label": "3", "x_play": "4"}
        self.assertEqual(slots.finalists(row, "x", 0), {3})
        self.assertEqual(slots.physical(row, "x_play"), "3")
        row["label"] = "0"
        self.assertEqual(slots.finalists(row, "x", 0), {0, 3})

    def test_a_masked_or_eliminated_slot_cannot_be_played(self):
        row = {
            "task": "dry-open",
            "block": "221",
            "label": "0",
            "visits": "16",
            "roots": "23",
            "first": "22100000",
            "episodes": "4096",
            "steps": "262144",
            "outcomes": "92",
        }
        left = "0" * 11 + "x" + "0" * 12
        for arm in "pwsxr":
            row[arm + "_rows"] = "368"
            row[arm + "_cut"] = left.replace("0", "3")
            for key in ("play", "pair", "all"):
                row[arm + "_" + key] = left
            for key in ("j", "jp", "ja"):
                row[arm + "_" + key] = "0"
        self.assertEqual(slots.check(row), 0)
        clone = "4" + left[1:]
        with self.assertRaisesRegex(ValueError, "bad slots"):
            slots.check(row | {"r_play": clone})
        with self.assertRaisesRegex(ValueError, "played outsider"):
            slots.check(row | {"x_play": clone})


if __name__ == "__main__":
    unittest.main()
