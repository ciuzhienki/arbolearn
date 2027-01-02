"""Standard-library checks for the archived node and graph captures."""

import csv
import json
import runpy
import unittest
from pathlib import Path

tool = runpy.run_path(str(Path(__file__).with_name("profile.py")))
ARCHIVE = tool["ARCHIVE"]


class ProfileAudit(unittest.TestCase):
    def setUp(self):
        self.reports = tool["load"](ARCHIVE)
        self.jit = json.loads((ARCHIVE / "jit.json").read_text())

    def render(self):
        return tool["render"](self.reports, self.jit)

    def test_rebuild_and_conserve_kernel_time(self):
        result = self.render()
        self.assertEqual(result, (ARCHIVE / "fits.csv").read_text())
        rows = list(csv.DictReader(result.splitlines()))
        self.assertEqual(len(rows), 9)
        for row in rows:
            self.assertEqual(int(row["nt_calls"]), 0 if row["task"] == "cliff" else 16)
            self.assertAlmostEqual(
                float(row["kernel_us"]),
                float(row["nt_us"]) + float(row["other_us"]),
                delta=0.0011,
            )

    def test_capture_memory_is_independent_of_allocator_calls(self):
        d = self.reports["lake", "stock"]
        m = d["driver_memory"]["device"]
        m["initial_bytes"] += 64
        m["allocated_bytes"] -= 64
        result = tool["node"](d)
        self.assertEqual(result["range_device_initial_bytes"], 64)
        self.assertEqual(result["range_device_allocated_bytes"], m["allocated_bytes"])
        self.assertEqual(result["allocation_api_calls"], 0)
        m["peak_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "peak"):
            tool["node"](d)

    def test_reject_unmatched_and_inconsistent_measurements(self):
        d = self.reports["inventory", "prefix"]
        for parent, key, value in [
            (d, "program_sha256", "a" * 64),
            (d, "workload_sha256", "a" * 64),
            (d, "replay_sha256", "a" * 64),
            (d["spec"], "sync", 6),
            (d, "repeat", 1),
            (d, "warmup", 0),
            (d["build"], "joint_rows", False),
            (d["kernels"], "total_ms", 0),
            (d["kernel_breakdown"][tool["NT"]], "calls", 0),
            (d["api_groups"]["allocate"], "calls", 1),
            (d["synchronization"]["event"], "calls", 7),
            (d["transfers"]["dtoh"], "bytes", 16),
            (self.jit["compiler_events"], "repeat", 1),
            (self.jit, "jax_unroll", 1),
        ]:
            with self.subTest(key=key):
                previous, parent[key] = parent[key], value
                try:
                    with self.assertRaises(ValueError):
                        self.render()
                finally:
                    parent[key] = previous

    def test_graphs_require_exact_launch_ids_and_disjoint_warmup(self):
        data = json.loads((ARCHIVE / "whole.json").read_text())
        tool["check_whole"](data)
        graph = data["current"]["graphs"]
        graph[8][2], graph[9][2] = graph[9][2], graph[8][2]
        with self.assertRaisesRegex(ValueError, "correlation"):
            tool["check_whole"](data)
        graph[7][1] = 0
        with self.assertRaisesRegex(ValueError, "capture counts"):
            tool["check_whole"](data)


if __name__ == "__main__":
    unittest.main()
