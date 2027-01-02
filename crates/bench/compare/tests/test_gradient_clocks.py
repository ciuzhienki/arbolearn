"""Synthetic SM readings and Rust output. No GPU, test binary, or NVML needed."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cubecl"))

import gradient_clocks as driver

EPOCH = 1_800_000_000_000_000_000


def reading(at, value):
    return {
        "start_unix_ns": EPOCH + at,
        "start_monotonic_ns": [at - 1, at + 1],
        "end_unix_ns": EPOCH + at + 4,
        "end_monotonic_ns": [at + 3, at + 5],
        "sm_mhz": value,
    }


def block():
    return {
        "start_unix_ns": EPOCH + 132,
        "end_unix_ns": EPOCH + 222,
        "times_ns": [1] * 64,
        "recorded": True,
        "model": "mlp",
        "rows": 17,
        "separate": True,
        "round": 0,
        "setup_ns": 123,
    }


def pair():
    return [
        block(),
        block()
        | {"recorded": False, "start_unix_ns": EPOCH + 223, "end_unix_ns": EPOCH + 313},
    ]


def fits(offset=0, size=3, trial=0, first=True):
    result = []
    for order, recorded in enumerate((first, not first)):
        start = EPOCH + 110 + (offset + order) * 200
        capture = 23 if recorded else 0
        result.append(
            block()
            | {
                "operation": "fit",
                "width": 31,
                "rate": 0.002,
                "steps": 12,
                "group_steps": size,
                "loss_reads": 1,
                "round": trial,
                "order": order,
                "recorded": recorded,
                "shared_setup_ns": 100,
                "capture_ns": capture,
                "setup_ns": 100 + capture,
                "first_fit_ns": 800,
                "warmups": 7,
                "start_unix_ns": start,
                "end_unix_ns": start + 180,
                "loss_max_abs": 1e-6,
                "weight_max_abs": 0.0,
            }
        )
    return result


def alternating(trial=0, first=True):
    rows = fits(offset=trial, trial=trial, first=first)
    start = rows[0]["start_unix_ns"]
    for row in rows:
        row.update(interleaved=True, start_unix_ns=start, end_unix_ns=start + 200)
    return rows


def samples():
    return [
        reading(100 + i * 30, x) for i, x in enumerate([600, 90, 1500, 1400, 1900, 700])
    ]


def clocks(points, record=None):
    result = driver.analyze([record or block()], points, 30)
    return result["results"][0]["clocks"]


class GradientClocks(unittest.TestCase):
    def test_fit_metadata_is_required_on_both_arms(self):
        for field in driver.FIT_TAGS:
            records = fits()
            for row in records:
                row.pop(field)
            with self.subTest(missing=field):
                self.assertTrue(driver.analyze(records, [], 30)["timing_issues"])
        for changes in [
            {"operation": "update"},
            {"order": 0},
            {"order": True},
            {"rate": 0},
            {"rate": 0.001},
            {"rate": 1e-60},
            {"width": 30},
            {"steps": 18},
            {"loss_reads": 2},
            {"loss_reads": True},
            {"group_steps": 0},
            {"group_steps": 5},
            {"group_steps": 6},
            {"setup_ns": 99},
            {"setup_ns": 111, "shared_setup_ns": 111},
            {"capture_ns": 23, "setup_ns": 123},
            {"warmups": False},
            {"first_fit_ns": 0},
        ]:
            recorded, eager = fits()
            with self.subTest(changes=changes):
                self.assertTrue(
                    driver.analyze([recorded, eager | changes], [], 30)["timing_issues"]
                )

    def test_invalid_fit_errors_fail_before_aggregation(self):
        for field in ("loss_max_abs", "weight_max_abs"):
            for value in (None, True, -1.0, "0", float("nan"), float("inf"), 1e100):
                rows = fits()
                rows[0][field] = value
                with self.subTest(field=field, value=value):
                    report = driver.analyze(rows, [], 30)
                    self.assertTrue(report["timing_issues"])
                    with self.assertRaises(ValueError):
                        driver.fit_summary(report)

    def test_fit_pairing_checks_protocol_order_and_setup(self):
        recorded, eager = fits()
        a, b = fits(offset=2, trial=1)
        for rows in (
            [recorded, pair()[1]],
            [recorded, eager | {"start_unix_ns": recorded["end_unix_ns"] - 1}],
            [recorded, a, eager, b],
            [recorded, eager, a | {"capture_ns": 24, "setup_ns": 124}, b],
            [recorded | {"capture_ns": 0, "setup_ns": 100}, eager],
        ):
            with self.subTest(rows=rows):
                self.assertTrue(driver.analyze(rows, [], 30)["timing_issues"])

    def test_old_trace_with_different_loss_barriers_cannot_form_a_pair(self):
        report = driver.analyze(fits(), [], 30)
        report["results"][0]["loss_reads"] = 4
        with self.assertRaises(ValueError):
            driver.fit_summary(report)

    def test_alternating_fits_share_coverage_but_keep_their_own_durations(self):
        recorded, eager = alternating()
        recorded["times_ns"] = [1] * 60 + [3] * 4
        eager["times_ns"] = [2] * 64
        # The two vectors fill the first window exactly. The next pair
        # starts at its end and lacks the final clock bracket.
        points = [reading(i, 1000 if i % 40 else 1100) for i in range(100, 501, 20)]
        rows = [recorded, eager, *alternating(trial=1, first=False)]
        report = driver.analyze(rows, points, 30)
        self.assertEqual(report["timing_issues"], [])
        self.assertTrue(report["clock_consistent"])
        a, b = report["results"][:2]
        self.assertEqual(a["clocks"], b["clocks"])
        (summary,) = driver.fit_summary(report)
        self.assertIs(summary["interleaved"], True)
        self.assertEqual(summary["covered_pairs"], 1)
        one, two = summary["pairs"]
        self.assertTrue(one["recorded_first"])
        self.assertFalse(two["recorded_first"])
        self.assertAlmostEqual(one["clock_spread"], 100 / 1100)
        self.assertNotIn("clock_spread", two)
        self.assertEqual(one["recorded"]["fits_per_second"], 64e9 / 72)
        self.assertEqual(one["eager"]["fits_per_second"], 5e8)
        self.assertEqual((one["median_ratio"], one["p95_ratio"]), (0.5, 1.5))
        b["clocks"]["inside"] += 1
        with self.assertRaises(ValueError):
            driver.fit_summary(report)

    def test_reject_mixed_modes_and_invalid_shared_windows(self):
        a, b = alternating()
        c, d = alternating(trial=1)
        unmarked = b.copy()
        del unmarked["interleaved"]
        for rows in (
            [a],
            [a, unmarked],
            [b, a],
            [a, a],
            [a, b, *fits(offset=1, trial=1)],
            [*fits(), *alternating(trial=2)],
            [
                a,
                b,
                c | {"start_unix_ns": a["end_unix_ns"] - 1},
                d | {"start_unix_ns": a["end_unix_ns"] - 1},
            ],
            [r | {"interleaved": True} for r in pair()],
            [r | {"interleaved": True} for r in fits()],
            [r | {"interleaved": False} for r in fits()],
            [a, b | {"interleaved": 1}],
            [a, b | {"interleaved": None}],
            [a, b | {"warmups": a["warmups"] + 1}],
            [a, b | {"start_unix_ns": a["start_unix_ns"] + 1}],
            [a, b | {"end_unix_ns": a["end_unix_ns"] + 1}],
            [a, b | {"times_ns": [3] * 64}],
        ):
            with self.subTest(rows=rows):
                report = driver.analyze(rows, [], 30)
                self.assertTrue(report["timing_issues"])
                with self.assertRaises(ValueError):
                    driver.fit_summary(report | {"timing_issues": []})

    def test_archived_fit_times_are_checked_again_before_summarizing(self):
        for make in (fits, alternating):
            for change in (
                {"start_unix_ns": True},
                {"end_unix_ns": None},
                {"times_ns": [1] * 63},
                {"times_ns": [True] * 64},
                {"times_ns": [0] * 64},
                {"times_ns": [4] * 64},
                {"times_ns": None},
            ):
                with self.subTest(mode=make.__name__, change=change):
                    report = driver.analyze(make(), [], 30)
                    report["results"][1].update(change)
                    with self.assertRaises(ValueError):
                        driver.fit_summary(report)
        report = driver.analyze(fits(), [], 30)
        report["results"][1]["start_unix_ns"] = EPOCH + 289
        with self.assertRaises(ValueError):
            driver.fit_summary(report)

    def test_fit_summary_uses_all_pairs_and_separates_group_sizes(self):
        g, e = fits()
        g["times_ns"] = [1] * 60 + [3] * 4
        e["times_ns"] = [2] * 64
        e2, g2 = fits(offset=2, trial=1, first=False)
        g2.update(times_ns=[2] * 64, loss_max_abs=2e-6, weight_max_abs=3e-6)
        rows = [g, e, e2, g2, *fits(offset=4, size=12)]
        # Only the first pair has complete clock coverage.
        points = [reading(i, 1000 if i % 40 else 1100) for i in range(100, 501, 20)]
        report = driver.analyze(rows, points, 30)
        self.assertEqual(report["timing_issues"], [])
        small, large = driver.fit_summary(report)
        self.assertNotIn("interleaved", small)
        self.assertEqual((small["group_steps"], large["group_steps"]), (3, 12))
        self.assertEqual((small["covered_pairs"], large["covered_pairs"]), (1, 0))
        self.assertEqual([p["recorded_first"] for p in small["pairs"]], [True, False])
        one, two = small["pairs"]
        self.assertAlmostEqual(one["clock_spread"], 100 / 1100)
        self.assertFalse(two["covered"])
        self.assertEqual(one["recorded"]["fits_per_second"], 64e9 / 72)
        self.assertEqual(one["eager"]["rows_per_second"], 5e8 * 12 * 17)
        self.assertEqual(one["median_ratio"], 0.5)
        self.assertEqual(one["p95_ratio"], 1.5)
        self.assertEqual(small["median_ratio"], 1.25)
        self.assertEqual(small["p95_ratio"], 1.75)
        self.assertEqual(small["loss_max_abs"], 2e-6)
        self.assertEqual(small["weight_max_abs"], 3e-6)
        self.assertEqual(len(large["pairs"]), 1)
        self.assertEqual(driver.fit_summary(driver.analyze(pair(), [], 30)), [])

    def test_optional_fit_report_is_separate_from_the_raw_trace(self):
        output = "\n".join("gradient_timing " + json.dumps(r) for r in fits())
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(driver, "capture", return_value=(0, output, [])),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            raw = Path(folder) / "raw.json"
            path = Path(folder) / "summary.json"
            args = ["--json", str(raw), "--fit-summary", str(path), "--", "test"]
            self.assertEqual(driver.main(args), 0)
            report = json.loads(raw.read_text())
            self.assertEqual(report["timing_issues"], [])
            self.assertNotIn("fit_summary", report)
            self.assertEqual(json.loads(path.read_text()), driver.fit_summary(report))
            args[3] = str(raw)
            with self.assertRaises(SystemExit):
                driver.main(args)
            self.assertEqual(json.loads(raw.read_text()), report)

    def test_cli_counts_one_clock_window_per_alternating_pair(self):
        output = "\n".join("gradient_timing " + json.dumps(r) for r in alternating())
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(driver, "capture", return_value=(0, output, [])),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            raw = Path(folder) / "raw.json"
            path = Path(folder) / "summary.json"
            args = ["--json", str(raw), "--fit-summary", str(path), "--", "test"]
            self.assertEqual(driver.main(args), 0)
            self.assertIn("0/1 shared windows covered", stdout.getvalue())
            self.assertEqual(len(json.loads(raw.read_text())["results"]), 2)
            self.assertIs(json.loads(path.read_text())[0]["interleaved"], True)

    def test_partial_reads_contribute_neither_brackets_nor_interior_extrema(self):
        row = clocks(samples())
        self.assertTrue(row["covered"])
        self.assertEqual(row["issues"], [])
        self.assertEqual((row["before_index"], row["after_index"]), (0, 5))
        self.assertEqual((row["sm_mhz_before"], row["sm_mhz_after"]), (600, 700))
        self.assertEqual((row["sm_mhz_min"], row["sm_mhz_max"]), (1400, 1500))
        self.assertEqual(row["inside"], 2)
        self.assertEqual(row["max_gap_ns"], 34)

    def test_gaps_missing_brackets_and_failed_reads_stay_visible(self):
        points = samples()
        short = clocks(points[1:-1])
        self.assertFalse(short["covered"])
        self.assertIsNone(short["sm_mhz_before"])
        self.assertIsNone(short["sm_mhz_after"])
        self.assertEqual(short["issues"], ["missing_bracket"])
        self.assertEqual(clocks([])["issues"], ["no_samples"])
        gap = clocks([points[0], *points[2:]])
        self.assertEqual(gap["issues"], ["long_gap"])
        self.assertEqual(gap["max_gap_ns"], 64)
        for missing in (0, None, True):
            points[2]["sm_mhz"] = missing
            row = clocks(points)
            self.assertIn("missing_mhz", row["issues"])
            self.assertIn("too_few_inside", row["issues"])
            self.assertEqual(row["inside"], 1)

    def test_backward_steps_smaller_than_the_period_are_detected(self):
        points = samples()
        for point in points[3:]:
            for key in ("start_unix_ns", "end_unix_ns"):
                point[key] -= 8
        row = clocks(points)
        self.assertFalse(row["covered"])
        self.assertEqual(row["issues"], ["clock_discontinuity"])
        self.assertIsNone(row["sm_mhz_min"])
        self.assertIsNone(row["sm_mhz_before"])

    def test_overlapping_blocks_are_never_reordered_or_dropped(self):
        records = [block(), block() | {"recorded": False}]
        report = driver.analyze(records, samples(), 30)
        self.assertFalse(report["clock_consistent"])
        for row, record in zip(report["results"], records, strict=True):
            self.assertFalse(row.pop("clocks")["covered"])
            self.assertEqual(row, record)
        self.assertEqual(report["samples"], samples())

    def test_invalid_rust_windows_and_step_vectors(self):
        for change, issue in [
            ({"end_unix_ns": None}, "missing_window"),
            ({"start_unix_ns": EPOCH + 260}, "clock_discontinuity"),
            ({"times_ns": [1] * 63}, "invalid_step_times"),
            ({"times_ns": [True] * 64}, "invalid_step_times"),
            ({"times_ns": [2] * 64}, "window_shorter_than_steps"),
        ]:
            row = clocks(samples(), block() | change)
            self.assertIn(issue, row["issues"])
            self.assertFalse(row["covered"])

    def test_capture_samples_before_during_and_after_the_command(self):
        command = ["binary", "a shell ; literal", "--nocapture"]
        reader = Mock(side_effect=[600, 1300, 700])
        with (
            patch.object(
                driver, "sm_clock", return_value=contextlib.nullcontext(reader)
            ),
            patch.object(driver.subprocess, "Popen") as start,
        ):
            child = start.return_value.__enter__.return_value
            child.poll.side_effect = [None, None, 0]
            child.wait.side_effect = [subprocess.TimeoutExpired(command, 1), 0]
            child.returncode = 0
            status, output, points = driver.capture(command, 10_000_000)
        self.assertEqual(start.call_args.args, (command,))
        self.assertFalse(start.call_args.kwargs.get("shell"))
        self.assertEqual((status, output), (0, ""))
        self.assertEqual([s["sm_mhz"] for s in points], [600, 1300, 700])

    def test_cli_keeps_records_on_failure_and_forwards_the_command(self):
        command = ["program", "--ignored", "--", "literal"]
        output = (
            "test foo ... "
            + "".join("gradient_timing " + json.dumps(row) + "\n" for row in pair())
            + "ok\n"
        )
        for status, extra, expected in [
            (0, "", 0),
            (0, "gradient_timing {", 2),
            (7, "", 7),
        ]:
            with (
                tempfile.TemporaryDirectory() as folder,
                patch.object(
                    driver, "capture", return_value=(status, output + extra, [])
                ) as capture,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                path = Path(folder) / "trace.json"
                argv = ["--json", str(path), "--interval-ms", "7", "--", *command]
                self.assertEqual(driver.main(argv), expected)
                capture.assert_called_once_with(command, 7_000_000)
                report = json.loads(path.read_text())
                self.assertEqual(report["returncode"], status)
                self.assertEqual(report["malformed"], [extra] if extra else [])
                self.assertEqual(report["timing_issues"], [])
                self.assertEqual(len(report["results"]), 2)
                for row, original in zip(report["results"], pair(), strict=True):
                    self.assertEqual(row.pop("clocks")["issues"], ["no_samples"])
                    self.assertEqual(row, original)

    def test_invalid_timings_fail_even_without_clock_samples(self):
        recorded, eager = pair()
        for rows in (
            [],
            [{}],
            [recorded],
            [recorded, recorded],
            [recorded, eager, eager],
            [recorded, eager | {"round": 1}],
            [recorded, eager | {"recorded": 0}],
            [recorded, eager | {"setup_ns": -1}],
            [recorded, eager | {"times_ns": [-1] * 64}],
            [recorded, eager | {"times_ns": [2] * 64}],
        ):
            output = "\n".join("gradient_timing " + json.dumps(r) for r in rows)
            with (
                self.subTest(rows=rows),
                tempfile.TemporaryDirectory() as folder,
                patch.object(driver, "capture", return_value=(0, output, [])),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                path = Path(folder) / "trace.json"
                self.assertEqual(driver.main(["--json", str(path), "--", "test"]), 2)
                report = json.loads(path.read_text())
                self.assertTrue(report["timing_issues"])
                self.assertEqual(len(report["results"]), len(rows))
