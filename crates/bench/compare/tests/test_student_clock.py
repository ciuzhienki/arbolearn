"""Exercise the student sampler with deterministic time and no CUDA runtime."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[1] / "python" / "othello_fit"),
]

import compare_student as driver
from test_gradient_clocks import EPOCH
from test_student_compare import ARCHIVE, raw

MS = 1_000_000
WINDOW = {"start_unix_ns": EPOCH + 5 * MS, "end_unix_ns": EPOCH + 46 * MS}


def point(start, mhz=1000):
    end = start + MS
    return {
        "start_unix_ns": EPOCH + start,
        "end_unix_ns": EPOCH + end,
        "start_monotonic_ns": [start, start],
        "end_monotonic_ns": [end, end],
        "sm_mhz": mhz,
    }


def series(late=0):
    # Two complete reads inside, just enough brackets, extra unrelated reads.
    return [point(i) for i in (0, MS, 11 * MS, 40 * MS + late, 51 * MS, 61 * MS)]


def observe(costs, messages, jitter=0):
    """Drive the actual sampler and selector with a single simulated clock."""
    now = 0
    reads = iter(costs)
    messages = list(messages)

    def clock():
        nonlocal now
        now += next(reads)
        return 1590

    def select(timeout):
        nonlocal now
        deadline = now + round(timeout * 1e9)
        at, _ = messages[0]
        if at <= deadline:
            now = max(at, now)
            return True
        now = deadline + jitter
        return False

    fake = SimpleNamespace(monotonic_ns=lambda: now, time_ns=lambda: EPOCH + now)
    selector = MagicMock()
    selector.__enter__.return_value.select.side_effect = select
    process = MagicMock()
    with (
        patch.object(driver, "time", fake),
        patch.object(driver.clocks, "time", fake),
        patch.object(driver.selectors, "DefaultSelector", return_value=selector),
        patch.object(driver.os, "read", side_effect=lambda *_: messages.pop(0)[1]),
        patch.object(driver, "process_memory", return_value={}),
        patch.object(driver, "gpu_mib", return_value=1),
        patch.object(driver, "cuda_libs", return_value=[]),
    ):
        return driver.observe(process, clock if costs else None)[0]


class ClockPoll(unittest.TestCase):
    def test_nvml_read_and_partial_messages_do_not_reset_the_tick(self):
        samples = observe([2 * MS] * 4, [(5 * MS, b"fit-"), (25 * MS, b"done\n")])
        self.assertEqual(
            [s["start_unix_ns"] - EPOCH for s in samples],
            [0, 10 * MS, 20 * MS, 25 * MS],
        )

    def test_scheduler_delay_does_not_accumulate(self):
        samples = observe(
            [MS, 2 * MS, 3 * MS, MS], [(27 * MS, b"fit-done\n")], jitter=MS
        )
        self.assertEqual(
            [s["start_unix_ns"] - EPOCH for s in samples],
            [0, 11 * MS, 21 * MS, 27 * MS],
        )

    def test_keep_an_overrun_and_avoid_a_burst_of_missed_ticks(self):
        samples = observe([35 * MS, MS, MS, MS], [(47 * MS, b"fit-done\n")])
        self.assertEqual(
            [s["start_unix_ns"] - EPOCH for s in samples],
            [0, 35 * MS, 40 * MS, 47 * MS],
        )
        self.assertEqual(samples[0]["end_unix_ns"], EPOCH + 35 * MS)
        # If the worker completed during the slow read, collect just its bracket.
        done = observe([35 * MS, MS], [(25 * MS, b"fit-done\n")])
        self.assertEqual(len(done), 2)

    def test_unavailable_nvml_does_not_block_the_handshake(self):
        self.assertEqual(observe([], [(123 * MS, b"fit-done\n")]), [])


class ClockEvidence(unittest.TestCase):
    def window(self, samples):
        result = driver.clock_window(samples, WINDOW)
        self.assertEqual(driver.clock_window(result["samples"], WINDOW), result)
        return result

    def test_frozen_limits_and_actual_cadence_are_separate(self):
        self.assertEqual(driver.POLL_NS, 10 * MS)
        self.assertEqual(
            driver.clock_rule(),
            {"min_inside": 2, "max_gap_ns": 30 * MS, "max_spread": 0.05},
        )
        good = self.window(series())
        self.assertTrue(good["covered"])
        self.assertEqual(good["inside"], 2)
        self.assertEqual(good["max_gap_ns"], 30 * MS)
        samples = series(1)
        bad = self.window(samples)
        self.assertFalse(bad["covered"])
        self.assertEqual(bad["issues"], ["long_gap"])
        self.assertEqual(bad["samples"], samples[1:-1])
        self.assertEqual(
            driver.clock_sampling(bad),
            {
                "median_interval_ns": 11 * MS - 1,
                "max_interval_ns": 29 * MS + 1,
                "max_read_ns": MS,
                "max_gap_indices": [1, 2],
            },
        )
        self.assertEqual(bad["max_gap_ns"], 30 * MS + 1)

    def test_replay_can_see_invalid_samples_and_missing_brackets(self):
        readings = series()
        readings.insert(3, point(21 * MS, None))
        missing = self.window(readings)
        self.assertEqual(missing["issues"], ["missing_mhz"])
        self.assertEqual(missing["samples"], readings[1:-1])
        self.assertEqual(driver.clock_sampling(missing)["max_gap_indices"], [1, 3])
        for points, key in [
            (series()[2:], "before_index"),
            (series()[:-2], "after_index"),
        ]:
            partial = self.window(points)
            self.assertIn("missing_bracket", partial["issues"])
            self.assertIsNone(partial[key])
            self.assertEqual(len(partial["samples"]), 3)
        shifted = series()
        shifted[0]["start_unix_ns"] += 1
        invalid = self.window(shifted)
        self.assertIn("clock_discontinuity", invalid["issues"])
        self.assertEqual(invalid["samples"], shifted)
        self.assertIsNone(driver.clock_sampling(invalid)["max_gap_indices"])
        empty = self.window([])
        self.assertEqual(empty["issues"], ["no_samples"])
        self.assertTrue(all(v is None for v in driver.clock_sampling(empty).values()))

    def test_distinguish_clock_drift_from_incomplete_coverage(self):
        peer = {"clocks": self.window(series())}
        for mhz, issues in [(1050, []), (1051, ["clock_drift"])]:
            points = series()
            points[1]["sm_mhz"] = mhz
            runs = {"rust": peer, "jax": {"clocks": self.window(points)}}
            spread = driver.paired_clock(runs)
            self.assertEqual(spread, (mhz - 1000) / 1000)
            self.assertEqual(driver.clock_issues(runs, spread), issues)
        runs = {"rust": peer, "jax": {"clocks": self.window(series(1))}}
        self.assertIsNone(driver.paired_clock(runs))
        self.assertEqual(driver.clock_issues(runs, None), ["jax.long_gap"])

    def test_saved_failed_windows_replay_without_dropping_slow_fits(self):
        def capture(command, _env):
            name = "rust" if "--student-training" in command else "jax"
            points = series(1 if name == "rust" else 0)
            data = raw(name, times_ns=[1, 40 * MS], **WINDOW)
            return data, points, {}, 100 * MS

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(driver, "capture", side_effect=capture),
            patch.object(driver, "accelerator", return_value=None),
            patch.object(driver.quality_student, "evaluate", return_value={}),
            redirect_stdout(io.StringIO()),
        ):
            out = Path(folder)
            path = out / "archive.json"
            path.write_bytes(ARCHIVE)
            args = SimpleNamespace(
                program=Path(sys.executable),
                group=2,
                repeats=2,
                warmup_ms=1,
                output=out,
                blocks=2,
                seed=42,
                keep_weights=False,
            )
            driver.run(args, path)
            meta = json.loads((out / "run.json").read_bytes())
            self.assertEqual(meta["clock_interval_ns"], driver.POLL_NS)
            self.assertEqual(meta["clock_rule"], driver.clock_rule())
            report = json.loads((out / "summary.json").read_bytes())
            self.assertFalse(report["clock_matched"])
            for i in range(2):
                pair = json.loads((out / f"pair-{i}.json").read_bytes())
                self.assertEqual(pair["clock_issues"], ["rust.long_gap"])
                rust = pair["arms"]["rust"]
                self.assertEqual(rust["times_ns"], [1, 40 * MS])
                self.assertEqual(rust["clocks"], self.window(series(1)))
                self.assertEqual(
                    rust["clock_sampling"], driver.clock_sampling(rust["clocks"])
                )


if __name__ == "__main__":
    unittest.main()
