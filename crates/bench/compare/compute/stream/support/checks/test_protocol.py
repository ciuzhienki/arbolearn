# usage: python3 -BS checks/test_protocol.py
"""Additional checks independent of the locked inference code."""

import csv
import importlib.util
import io
import lzma
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cohort
import contrasts as c
import evidence
import run

spec = importlib.util.spec_from_file_location(
    "support_archive_review", cohort.HERE / "review.py"
)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class SortedDraws:
    def __init__(self, count):
        self.tail = count
        self.position = 0

    def choices(self, population, k):
        if k != 2 or len(population) != 2:
            raise ValueError("need two synthetic clusters")
        self.position += 1
        if self.position <= self.tail:
            return 0, 0
        if self.position > 200_000 - self.tail:
            return 1, 1
        return 0, 1


def row(task, i):
    replay, initial = cohort.shifted(task, 100 + i, 300 + i)
    return {
        "info": {
            "legal": [],
            "parameters": 0,
            "initial": initial,
            "spec": {
                "seed": replay,
                "task": task,
                "hidden": 127,
                "method": "double",
                "steps": 1536,
                "batch": cohort.TASKS[task],
                "engine": "schedule",
                "boundary": "fit",
                "gamma": 0.95,
                "inference": "resident",
                "sync": 28,
                "rate": 0.004,
            },
        },
        "reads": [[t] for t in cohort.DATES],
        "windows": [{"end": t} for t in c.BUDGETS],
    }


class Protocol(unittest.TestCase):
    def test_both_bootstrap_endpoints_land_on_draw_113(self):
        for count, expected in ((112, (0.5, 0.5)), (113, (0.0, 1.0))):
            with patch.object(
                c.intervals.random, "Random", return_value=SortedDraws(count)
            ):
                output = c.intervals.bootstrap(
                    {"test": (0.0, 1.0)}, alpha=112.5 / 200_000
                )
            self.assertEqual(output["test"], expected)

    def test_only_second_and_third_fits_lose(self):
        mean = [0, -2, 0] + [0] * (c.N - 3)
        reset = [0, 0, -2] + [0] * (c.N - 3)
        result = c.risk(mean, reset, 1)
        self.assertEqual((result["severe"], result["severe_pairs"]), (2, 2))
        self.assertEqual(c.intervals.clusters(mean[:4]), [-1, 0])

    def test_reference_survives_even_with_single_draws(self):
        for count in (1, 2, 21):
            self.assertTrue(evidence.allowed([[count, 0], [0, 1]], [0, 1], [0, 1]))

    def test_rejects_out_of_order_or_cross_panel_fits(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for i in (1, 3, 10002):
                with lzma.open(folder / "a.jsonl.xz", "wb") as out:
                    for index in (1, i):
                        out.write(cohort.canonical([row(t, index) for t in c.TASKS]))
                with self.assertRaisesRegex(ValueError, "wrong trajectory"):
                    list(cohort.read(folder, "a", {"a": (100, 300)}))

    def test_archive_hash_failure_precedes_statistics(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            folder = source / "records"
            folder.mkdir()
            for name in run.files(cohort.PANELS):
                (folder / name).write_bytes(b"x")
            (source / "records.sha256").write_text(run.inventory(folder, cohort.PANELS))
            (folder / "a.jsonl.xz").write_bytes(b"y")
            with (
                patch.object(review, "HERE", source),
                self.assertRaisesRegex(ValueError, "different observation archive"),
            ):
                review.reports(folder, False)

    def test_report_selects_the_matching_exchange(self):
        sample = SimpleNamespace(
            outcomes={
                k: SimpleNamespace(mean=v, start=0.0)
                for k, v in {
                    "pooled": 3.0,
                    "repeated": 5.0,
                    "fixed": 0.0,
                    "uniform": 0.0,
                    "exchange_pooled": 1.0,
                    "exchange_repeated": 2.0,
                    "grid": 0.0,
                    "planner": 0.0,
                }.items()
            }
        )
        groups = {key: [sample] * c.N for key in product(c.TASKS, c.BUDGETS)}

        def constant(groups, alpha):
            self.assertEqual(alpha, 112.5 / 200_000)
            return {key: (v[0], v[0]) for key, v in groups.items()}

        with patch.object(c.intervals, "bootstrap", side_effect=constant):
            summary = c.report(groups)["summary.tsv"]
        rows = list(csv.DictReader(io.StringIO(summary), delimiter="\t"))
        self.assertEqual(len(rows), 44)
        for entry in rows:
            if entry["control"] == "exchange":
                self.assertEqual(
                    float(entry["delta"]), 2 if entry["selector"] == "pooled" else 3
                )
            self.assertEqual(entry["gain"], "0")


if __name__ == "__main__":
    unittest.main()
