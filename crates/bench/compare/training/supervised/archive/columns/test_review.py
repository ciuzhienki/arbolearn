"""Check layout identity and failure handling on in-memory copies of A16 data."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from columns import review


class Columns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the metadata checks before collecting any new measurements.
        path = review.gpu.HERE / "bound32.jsonl.gz"
        base, data = review.gpu.read_panel(path, None, False)
        cls.files = json.loads(data.partition(b"\n")[0])["hashes"]
        cls.files["supervised"] = cls.files.pop("ml10")
        cls.versions = {"jax": base["ce-odd-group"][0]["trials"][0]["jax"]["jax"]}
        cls.panels = {}
        for layout, (width, columns) in review.LAYOUTS.items():
            reports = deepcopy(base)
            for report, _ in reports.values():
                report["execution"]["rolling_width"] = report["rolling_width"] = width
                if columns:
                    report["execution"]["packed_columns"] = True
                for t in report["trials"]:
                    t["rolling_width"] = width
                    t["build"].update(packed_columns=columns, cpu_plan=False)
            cls.panels[layout] = reports

    def test_cannot_exchange_layouts(self):
        review.check_panels(self.panels, self.files, self.versions)
        swapped = self.panels | {
            "columns8": self.panels["plain8"],
            "plain8": self.panels["columns8"],
        }
        with self.assertRaises(ValueError):
            review.check_panels(swapped, self.files, self.versions)

    def test_only_the_layout_can_change(self):
        for change in (
            lambda r, t: r["execution"].update(affinity=[2, 3]),
            lambda r, t: r["spec"].update(seed=42),
            lambda r, t: t.update(fixture="0" * 64),
            lambda r, t: t["build"].update(profile_rolling=False),
            lambda r, t: t["jax"].update(device="cpu"),
            lambda r, t: t["times_ns"]["rust"].pop(),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                panels = deepcopy(self.panels)
                report = panels["columns8"]["mse-wide-group"][0]
                change(report, report["trials"][0])
                with self.assertRaises(ValueError):
                    review.check_panels(panels, self.files, self.versions)

    def test_trajectory_failure_withholds_only_its_own_timing(self):
        panels = deepcopy(self.panels)
        report = panels["columns8"]["mse-wide-group"][0]
        report["timing"] = "numerical_mismatch"
        report["trials"][0]["trajectory_match"] = False
        del report["summary"], report["paired"]
        text = "\n".join(review.tables(panels))
        self.assertEqual(text.count("mismatch"), 1)
        self.assertIn("| mse-wide | columns8 | mismatch |", text)
        self.assertIn("| mse-wide | columns8 | - | - |", text)
        self.assertIn("| mse-wide | columns8 | 0 | 1 |", text)


if __name__ == "__main__":
    unittest.main()
