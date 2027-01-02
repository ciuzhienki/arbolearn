"""Offline replay and pairing checks for the published braking tables."""

import csv
import io
import json
import unittest
from copy import deepcopy

import report


class Braking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = report.load()
        cls.results = report.summarize_all(cls.panels)

    def test_tables_and_total_work(self):
        text = report.DATA.with_name("README.md").read_text()
        for table in report.tables(self.results):
            self.assertIn("\n".join(table), text)
        self.assertEqual(
            self.results["actual_cost"],
            {
                "fits": 78,
                "updates": 79872,
                "draws": 5111808,
                "simulator": 423289,
                "diagnostic_steps": 46697,
            },
        )

    def test_excludes_both_pilot_runs(self):
        pilot = self.panels["pilot"][0]["flat"]
        self.assertEqual([report.stops(x) for x in pilot["test"]], [117, 126, 73])
        self.assertEqual(len(self.results["pooled"]["flat"]["fits"]), 24)
        self.assertNotIn(
            31, {x["seed"] for x in self.results["pooled"]["flat"]["fits"]}
        )

    def test_crossed_paths_and_simulator_work(self):
        both = self.results["pooled"]["flat"]
        self.assertEqual(sum(f["forks"] for f in both["fits"]), 2001)
        for fit in both["fits"]:
            self.assertEqual((fit["mismatches"], fit["rng_mismatches"]), (0, 0))
            self.assertAlmostEqual(fit["reward"], fit["first"] + fit["later"])
        for block in self.panels["a"] + self.panels["b"]:
            for fit in block.values():
                for idx, trial in enumerate(fit["validation"]):
                    self.assertEqual(trial["guard"], 0)
                    k, updates, n, steps = report.chosen(fit, "early", idx)
                    if trial["stop"]:
                        self.assertEqual((k, updates, n), (0, 512, 64))
                        self.assertEqual(steps, sum(trial["steps"][:2]))
                    else:
                        self.assertEqual(
                            (updates, n, steps), (1024, 96, sum(trial["steps"]))
                        )

    def test_failure_rows_retain_seed_and_start(self):
        def export(seed):
            stream = io.StringIO()
            report.failures(self.panels, seed, stream)
            stream.seek(0)
            return list(csv.DictReader(stream))

        rows = export(None)
        self.assertEqual(len(rows), 726)
        self.assertEqual(export(6231944), [r for r in rows if r["seed"] == "6231944"])
        pilot = [r for r in export(31) if r["method"] == "flat"]
        self.assertEqual(sum(r["failed512"] < r["failed1024"] for r in pilot), 54)
        self.assertEqual(
            [r["start"] for r in pilot if r["failed512"] > r["failed1024"]], ["94"]
        )
        with self.assertRaisesRegex(ValueError, "unknown training seed"):
            export(0)

    def test_damaged_records_rejected(self):
        src = self.panels["pilot"][0]["flat"]
        for path, replacement in (
            (("seed",), 1),
            (("validation", 0, "seed"), 913),
            (("validation", 0, "stop"), True),
            (("validation", 0, "steps"), [0, 1, 2]),
            (("validation", 0, "early"), 0),
            (("test", 1, "reward"), 0.5),
            (("test", 2, "failed"), [0, 0]),
            (("test", 2, "timeouts"), -1),
            (("cross", 0, "r", 3), 0.5),
            (("cross", 1, "steps", 0), 0),
            (("cross", 1, "prefix"), 24),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                row = deepcopy(src)
                parent = row
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = replacement
                report.check(row, "pilot", 0, "flat")

    def test_complete_replicates_and_fixed_order(self):
        rows = [json.loads(line) for line in report.DATA.read_text().splitlines()[:6]]
        with self.assertRaisesRegex(ValueError, "incorrect fit count"):
            report.load_panel(rows[1:], "pilot")
        with self.assertRaises(ValueError):
            report.load_panel(rows[::-1], "pilot")
        rows[-1]["test"][0]["steps"] += 1
        with self.assertRaisesRegex(ValueError, "pilot not reproducible"):
            report.load_panel(rows, "pilot")


if __name__ == "__main__":
    unittest.main()
