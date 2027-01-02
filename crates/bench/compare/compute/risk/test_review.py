# usage: python3 -BS test_review.py
"""Offline checks using small synthetic rows and the documented pilot seed."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / "reuse"))

from audit import extended
from design import CAPS, FAMILIES, FIXED, bootstrap, select, tail
from review import Study, ledger, level, scores
from sample import seeds


class Audit(unittest.TestCase):
    def test_censored_and_delayed_calls_are_charged(self):
        ok = "4:19:3:72:5:1:16:1:1"
        self.assertEqual(ledger(ok, 3, 0, 96, "u")[7], 1)
        for bad in (
            ok.replace(":5:", ":4:"),
            ok.replace(":16:", ":1:"),
            ok.replace(":72:", ":77:"),
        ):
            with self.assertRaises(ValueError):
                ledger(bad, 3, 0, 96, "u")
        with self.assertRaises(ValueError):
            ledger(ok, 0, 36, 96, "u")

    def test_reuse_accounts_for_every_retained_and_discarded_step(self):
        # A 16-step probe falls before three full simulations and a five-step fragment.
        first = "4:19:3:72:5:1:16:1:1"
        good = "6:69:0:0:0:1:1:0"
        self.assertEqual(extended(f"{first}:{good}", 3, 0, 96, "u")[10], 69)
        for suffix in ("6:70:0:0:0:1:1:0", "6:69:0:0:5:1:1:0", "6:69:1:0:0:1:1:0"):
            with self.assertRaises(ValueError):
                extended(f"{first}:{suffix}", 3, 0, 96, "u")

    def test_chance_law_matches_the_independent_pilot(self):
        self.assertEqual(level(999, 10000, 0), 0.8515586402038758)
        self.assertNotEqual(level(999, 10000, 0), level(999, 10001, 0))

    def test_reject_unpaid_falls_and_nonfinite_values(self):
        row = ["policy", "test", "2" * 18, -64, 0, 0, 0, 64, 1, -64, 0, 0, 0, 64 / 18]
        self.assertEqual(scores(row, 2)[5], 1)
        for index, value in [(5, 1), (3, "nan"), (2, "4" * 18)]:
            changed = row.copy()
            changed[index] = value
            with self.assertRaises(ValueError):
                scores(changed, 2)

    def test_coverage_and_commitments_are_required(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                Study().load(folder, {"blind1": 4}, None)
            bad = folder / "seeds.tsv"
            bad.write_text("blind1\t4\n")
            with self.assertRaises(ValueError):
                seeds(bad, ("blind1",))

    def test_tail_boundary_and_paired_draws(self):
        self.assertAlmostEqual(tail(list(range(25))), 0.2)
        a = [(12, 0.75), (-20, 0.25)]
        b = [(9, 0.5), (-23, 0.0)]
        self.assertEqual(
            bootstrap(a, b, 0.05, True, count=32),
            ((3.0, 3.0), (0.25, 0.25), (3.0, 3.0)),
        )

    def test_validation_cannot_rescue_a_rejected_split(self):
        data = Study().data
        for panel in ("development", "validation"):
            for b in range(4):
                for cap in CAPS:
                    for f in FAMILIES:
                        for i, k in enumerate(FIXED):
                            score = (
                                (2, 1, 0, -1)
                                if panel == "development"
                                else (0, 1, 99, 99)
                            )
                            data[panel, b, cap][f + k].append((score[i], 1))
        choices, _ = select(data)
        self.assertEqual(choices["cliff", 96, "local"], ("local25", "local0"))
        self.assertEqual(choices["bridge", 768, "joint"], ("joint25", "joint0"))


if __name__ == "__main__":
    unittest.main()
