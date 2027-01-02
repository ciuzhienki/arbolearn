"""Pinned CPU diagnostics stay outside timing and scheduling counters."""

import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "crates/device/bench"))
import control
import control_profiling as profile
from audits import cpu

WORKER = SimpleNamespace(pid=1234)
CORE = profile.CoreSample(2, 2200000, {7: (10, 3, 5, 12, 3, 2, 1, 0)})


class Core(unittest.TestCase):
    def test_range_list_excludes_self_and_guest_counters(self):
        rows = (
            "cpu 1 2\ncpu2 0 0\ncpu3 1 2 3 4 5 6 7 8 9 10\ncpu7 4 5 6 7 8 9 1 2 3 4\n"
        )
        with (
            patch.object(profile.sys, "platform", "linux"),
            patch.object(
                profile.os, "sched_getaffinity", return_value={2}, create=True
            ),
            patch.object(Path, "read_text", side_effect=["2100000", "2-3,7\n"]),
            patch.object(Path, "open", return_value=io.StringIO(rows)),
        ):
            data = profile.pinned_core(WORKER)
        self.assertEqual(data.khz, 2100000)
        self.assertEqual(data.siblings[3], (1, 2, 3, 4, 5, 6, 7, 8))
        self.assertEqual(set(data.siblings), {3, 7})

    def test_missing_file_keeps_cpu_only_and_broad_mask_skips_all_reads(self):
        with (
            patch.object(profile.sys, "platform", "linux"),
            patch.object(
                profile.os,
                "sched_getaffinity",
                side_effect=[{2}, {2, 3}, PermissionError()],
                create=True,
            ),
            patch.object(Path, "read_text", side_effect=PermissionError()) as read,
        ):
            self.assertEqual(
                profile.pinned_core(WORKER), profile.CoreSample(2, None, None)
            )
            self.assertIsNone(profile.pinned_core(WORKER))
            self.assertIsNone(profile.pinned_core(WORKER))
            self.assertEqual(read.call_count, 2)

    def test_intervals_need_matching_topology_and_monotone_counters(self):
        def later(ticks):
            return profile.CoreSample(2, None, {7: ticks})

        end = later((13, 3, 5, 15, 4, 2, 2, 0))
        result = profile.report_core(CORE, end)
        self.assertEqual(result["siblings"], [{"cpu": 7, "active": 4, "total": 8}])
        for x in [CORE, later((12, 3, 5, 19, 2, 2, 1, 0))]:
            data = profile.report_core(CORE, x)["siblings"][0]
            self.assertIsNone(data["active"])
            self.assertIsNone(data["total"])
        self.assertIsNone(profile.report_core(CORE, None))
        self.assertIsNone(profile.report_core(CORE, profile.CoreSample(3, 0, None)))
        self.assertIsNone(
            profile.report_core(CORE, profile.CoreSample(2, None, {}))["siblings"]
        )

    def test_only_sample_measured_diagnostics_without_a_gpu_clock(self):
        events = []

        def snap(_worker):
            events.append("sample")
            return CORE

        def run(*_):
            events.append("run")
            return {"times_ns": [1]}

        with (
            patch.object(control, "pinned_core", side_effect=snap),
            patch.object(control, "call", side_effect=run),
            patch.object(control, "scheduling", return_value={}),
        ):
            for details, condition, clock in [
                (None, {}, None),
                ([], None, None),
                ([], {}, lambda: 1),
            ]:
                control.measure_block(
                    WORKER, "train", 1, details, clock=clock, condition=condition
                )
            fields = {}
            control.measure_block(WORKER, "train", 1, [], condition=fields)
        self.assertEqual(events, ["run", "run", "run", "sample", "run", "sample"])
        self.assertEqual(fields["pinned_cpu"]["cpu"], 2)


class Export(unittest.TestCase):
    def test_a_missing_peer_counter_cannot_look_idle(self):
        data = {
            "cpu": 2,
            "before_khz": 800000,
            "after_khz": 2200000,
            "siblings": [
                {"cpu": 5, "total": 4, "active": 1},
                {"cpu": 7, "total": None, "active": None},
            ],
        }
        self.assertIsNone(cpu.details(data)["busy_ticks"])
        first, second = data["siblings"]
        second.update(total=6, active=3)
        self.assertEqual(cpu.details(data)["busy_ticks"], 4)
        self.assertEqual(cpu.details(data)["total_ticks"], 10)
        for change in (
            {"total": 2},
            {"cpu": 2},
            {"cpu": first["cpu"]},
            {"active": True},
            {"active": None},
            {"active": -1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cpu.details(data | {"siblings": [first, second | change]})

    def test_distinct_block_and_side_order_survives_optional_observations(self):
        def sample(n):
            return {
                "pinned_cpu": {
                    "cpu": n,
                    "before_khz": None,
                    "after_khz": None,
                    "siblings": [],
                }
            }

        observed = {k: None for k in cpu.FIELDS}
        timings = {
            "rust": {"blocks_ns": [[10], [20], [30]]},
            "jax": {"blocks_ns": [[11], [21], [31]]},
        }
        profiles = [
            {"conditions": {"rust": [sample(i)], "jax": [sample(i + 10)]}}
            for i in range(3)
        ]
        rows = list(cpu.blocks(timings | {"diagnostics": profiles}, "jax", observed))
        self.assertEqual([r["cpu"] for r in rows], [0, 10, 1, 11, 2, 12])
        self.assertEqual([r["median_ns"] for r in rows], [10, 11, 20, 21, 30, 31])
        self.assertEqual([r["side"] for r in rows], ["rust", "jax"] * 3)
        for r in cpu.blocks(timings, "jax", observed):
            self.assertIsNone(r["cpu"])


if __name__ == "__main__":
    unittest.main()
