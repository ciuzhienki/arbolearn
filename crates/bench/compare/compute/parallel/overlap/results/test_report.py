"""Offline checks with artificial aggregates only."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import report


def fixture():
    outcome = dict.fromkeys(
        (
            "choose_a",
            "gross",
            "net",
            "regret",
            "hit",
            "severe",
            "gate",
            "avoidable",
            "gate_and_impulse",
            "gate_and_live_impulse",
            "tie_decisions",
            "tie_choices_a",
            "mean_reported_gap",
            "within_cell_variance",
        ),
        0,
    )
    outcome["regret"] = 0.0123456789
    group = {"cells": 7, "methods": {"X": outcome}}
    pair = {
        "candidate": "X",
        "other": "Y",
        "wins": 1,
        "losses": 2,
        "worst_regression": 0.5,
        "disagreement": 0.75,
        "weighted_disagreement": 0.125,
        "net_gain": -0.125,
        "excess_severe": 0,
        "excess_avoidable": 0.01,
        "raw_gate_change": -0.1,
    }
    center = {
        "scene": [-1, 3, True],
        "shock": 1,
        "all_empirical_mse": 0.01,
        "optimal_center_minus_shift": -0.1,
        "minimum_variance": 0.005,
        "mid_better_signed_e": [-0.4, 0.6],
        "mid_theory_at_minus_half_zero_plus_half": [0.05, 0.01, 0.02],
    }
    clock = {
        "count": 1,
        "designs": {"X": {"generation_ns": 11, "exposure_reduction_ns": 7}},
    }
    return {
        "slices": {"all": group, "test": group},
        "centers": [center],
        "ledger": {"X": {"charge": 4}},
        "collection": {"timing": [clock, clock]},
        "comparisons": {
            "passive": [
                {
                    **pair,
                    "weighted_upper": 0.333333333334,
                    "ceiling_exact": "1/3",
                    "exclude_for_budget_ceiling": False,
                }
            ],
            "active": [],
            "candidate_pairs": [],
            "vs_direct": [pair],
        },
    }


class TestReport(unittest.TestCase):
    def test_public_inputs(self):
        pins, key = report.materials()
        self.assertEqual(len(key), 32)
        self.assertEqual(set(pins), {"source.sha256", "key.bin", "overlap"})

    def test_unknown_receipt_and_overlapping_paths(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work).resolve()
            data = root / "run"
            data.mkdir()
            with self.assertRaises(FileNotFoundError):
                report.report(data, root / "out")
            receipt = data / "run.json"
            receipt.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "wrong archived receipt"):
                report.report(data, root / "out")
            for dest in (data / "tables", data, root):
                with self.assertRaisesRegex(ValueError, "separate"):
                    report.report(data, dest)
            self.assertEqual(list(data.iterdir()), [receipt])
            self.assertEqual(receipt.read_bytes(), b"{}")
            self.assertFalse(list((root / "out").iterdir()))

    def test_distinct_receipt_for_replay(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            data = root / "run"
            data.mkdir()
            binary = root / "fresh"
            binary.write_bytes(b"new")
            receipt = data / "run.json"
            receipt.write_bytes(b"{}")
            with (
                patch.object(report.subprocess, "run") as call,
                patch.object(report, "check_result") as check,
            ):
                call.return_value.stdout = b"{}"
                report.verified(data, root, binary)
                _, pins, exe, receipt_sha = check.call_args.args
                self.assertEqual(exe, report.digest(binary))
                self.assertEqual(receipt_sha, report.digest(receipt))
                self.assertEqual(report.digest(root / "key.bin"), pins["key.bin"])
                self.assertEqual(call.call_args.args[0][-3:], [exe, receipt_sha, data])
            self.assertEqual(list(data.iterdir()), [receipt])

    def test_tables(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            data = root / "run"
            data.mkdir()
            out = root / "tables"
            with patch.object(report, "verified", return_value=fixture()) as check:
                report.report(data, out)
                check.assert_called_once()
                with self.assertRaises(FileExistsError):
                    report.report(data, out)
            self.assertEqual({x.name for x in out.iterdir()}, set(report.FILES))

            def load(name):
                with (out / name).open(newline="") as source:
                    return list(csv.DictReader(source, delimiter="\t"))

            pairs = load("comparisons.tsv")
            self.assertEqual(pairs[0]["weighted_upper"], "0.333333333334")
            self.assertEqual(pairs[0]["net_gain"], "-0.125000000")
            self.assertEqual(pairs[1]["weighted_upper"], "")
            self.assertEqual(load("slices.tsv")[0]["X"], "0.0123457")
            self.assertEqual(load("timing.tsv")[0]["generation_ns_sum"], "22")
            self.assertEqual(load("timing.tsv")[0]["packets"], "16")
            self.assertEqual(load("centers.tsv")[0]["mid_error_low"], "-0.400000000000")
            self.assertEqual(load("methods.tsv")[0]["charge"], "4")
            self.assertFalse(list(data.iterdir()))

    def test_no_inward_limit(self):
        bad = fixture()
        bad["comparisons"]["passive"][0]["weighted_upper"] = 0.333333333333
        with self.assertRaisesRegex(ValueError, "misrounded"):
            list(report.comparisons(bad))
        with self.assertRaises(ValueError):
            report.fixed(float("nan"))

    def test_wrong_replay_rejected(self):
        pins, _ = report.materials()
        doc = {
            "phase": "dev",
            "domain": "overlap-dev-v1",
            "blocks": 256,
            "ticks_checked": 983040,
            "source_lock_sha256": pins["source.sha256"],
            "key_sha256": pins["key.bin"],
            "words_sha256": report.INPUT,
            "ticks_sha256": "other",
            "receipt_sha256": "receipt",
        }
        with self.assertRaisesRegex(ValueError, "wrong development replay"):
            report.check_result(doc, pins, "binary", "receipt")


if __name__ == "__main__":
    unittest.main()
