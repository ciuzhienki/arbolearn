"""Retain the clock audit even when no timing conclusion is possible."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cubecl"))

import conditions
from audits import control as audit


def trial():
    def at(mhz):
        return {"sm_mhz_before": 1000, "sm_mhz_after": mhz}

    def case(reading):
        return {
            "jax": {"blocks_ns": [[2], [2]]},
            "rust": {"blocks_ns": [[1], [1]]},
            "clocks": {"pairs": 2, "limit": 0.05},
            "diagnostics": [
                {"conditions": {"rust": [at(980)], "jax": [at(mhz)]}}
                for mhz in (950, reading)
            ],
        }

    return {
        "peer": "jax",
        "blocks": 2,
        "max_clock_spread": 0.05,
        "results": {"lake": {"train": case(900), "infer": case(None)}},
        "clock_mismatches": ["lake/train", "lake/infer"],
    }


class ClockAudit(unittest.TestCase):
    def test_rejected_reports_export_clock_ranges_without_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad-clock.json"
            path.write_text(json.dumps(trial()), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                conditions.main(["--clocks-only", str(path)])
        train, infer = csv.DictReader(io.StringIO(out.getvalue()))
        self.assertEqual(train["trial"], "bad-clock")
        self.assertEqual(train["matched"], "1")
        self.assertEqual(train["max_spread"], "0.1")
        self.assertEqual(train["peer_min_mhz"], "900")
        self.assertEqual(train["missing"], "0")
        self.assertEqual(infer["missing"], "1")
        self.assertEqual(infer["max_spread"], "0.05")
        self.assertFalse(any("ratio" in key or "median" in key for key in train))

    def test_missing_pair_cannot_borrow_another_process_reading(self):
        data = trial()
        before, after = data["results"]["lake"]["train"]["diagnostics"]
        for side in ("rust", "jax"):
            before["conditions"][side].append(after["conditions"][side].pop())
        with self.assertRaisesRegex(ValueError, "paired blocks"):
            list(audit.clock_rows(data))

    def test_stale_clock_results_fail_before_publishing_an_earlier_file(self):
        data = trial()
        data["clock_mismatches"] = []
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / f"{name}.json" for name in ("first", "last")]
            a.write_text(json.dumps(trial()), encoding="utf-8")
            b.write_text(json.dumps(data), encoding="utf-8")
            with (
                contextlib.redirect_stdout(io.StringIO()) as out,
                contextlib.redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                conditions.main(["--clocks-only", str(a), str(b)])
        self.assertIn("inconsistent clock mismatch", err.getvalue())
        self.assertEqual(out.getvalue(), "")

    def test_diagnostic_ratios_also_check_the_clock_mismatch_list(self):
        data = trial()
        data["clock_mismatches"] = []
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stale.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with (
                contextlib.redirect_stdout(io.StringIO()) as out,
                contextlib.redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                conditions.main(["--thread-costs", str(path)])
        self.assertIn("inconsistent clock mismatch", err.getvalue())
        self.assertEqual(out.getvalue(), "")
