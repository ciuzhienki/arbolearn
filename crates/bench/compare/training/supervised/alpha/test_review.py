"""Exercise the CPU review on historical samples without importing the workers."""

import json
import sys
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alpha import review


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (review.HERE.parent / "archive/plan/cpu.jsonl").open() as data:
            cls.history = review.restore(map(json.loads, data))

    def test_failed_report_contributes_quality_only(self):
        failed = self.history["ce-wide-group"][0]
        self.assertFalse(review.eligible([failed]))
        self.assertEqual(review.timing([]), [0, 0, 0] + ["-"] * 10)
        values = review.quality([failed])
        self.assertEqual(values[:2], [301 / 512] * 2)
        self.assertEqual(values[4:], ["-"] * 4)

    def test_throughput_and_missing_peak(self):
        report = deepcopy(self.history["mse-wide-group"][0])
        blocks = [t["times_ns"]["rust"] for t in report["trials"]]
        report["trials"][0]["memory"]["rust"]["peak_mib"] = None
        values = review.timing([report])
        self.assertEqual(values[:3], [12, 12, 8])
        self.assertEqual(values[7], 128 * 32 * 31 * 12 * 1e9 / sum(map(sum, blocks)))
        self.assertEqual(values[8], "missing")
        self.assertGreater(values[12], 0)

    def test_distinct_cases_same_fixture_and_workers(self):
        # Only exercise the cross-report checks. Reuse measured samples to
        # stand in for each missing seed without writing any synthetic data.
        panels = {mode: {} for mode in review.MODES}
        for mode, seed, objective, shape, boundary in product(
            review.MODES,
            review.SEEDS,
            review.OBJECTIVES,
            review.SHAPES.values(),
            review.BOUNDARIES,
        ):
            report = deepcopy(self.history[f"{objective}-{shape}-group"][0])
            report["spec"]["seed"] = seed
            report["boundary"] = boundary
            report["execution"]["cpu_plan"] = mode == "plan"
            report["trials"] = [
                next(t for t in report["trials"] if t["order"][0] == s)
                for s in review.SIDES
            ]
            for t in report["trials"]:
                t["build"]["cpu_plan"] = mode == "plan"
                t["fixture"] += str(seed)
            panels[mode][f"{seed}-{objective}-{shape}-{boundary}"] = (report, 0)
        self.assertEqual(len(review.check(panels)), 144)
        name, (report, _) = panels["plan"].popitem()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            review.check(panels)
        panels["plan"][name] = (report, 0)
        report["trials"][0]["fixture"] += "x"
        with self.assertRaisesRegex(ValueError, "input drift"):
            review.check(panels)


if __name__ == "__main__":
    unittest.main()
