"""Request diagnostics stay separate from worker timings and scheduler gates."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control
import control_config
import control_profiling


class RequestDiagnostics(unittest.TestCase):
    def test_linux_state_comes_from_the_same_stat_record_as_placement(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = root / "9"
            task.mkdir()
            (task / "comm").write_text("q) worker")
            tail = " ".join(map(str, range(4, 53)))

            def sample(state, counters):
                (task / "stat").write_text(f"9 (q) worker) {state} {tail}")
                (task / "schedstat").write_text(counters)
                with patch.object(control_profiling, "Path", return_value=root):
                    return control.scheduling(SimpleNamespace(pid=9))

            before = sample("R", "1 2 3")
            after = sample("S", "101 22 4")
            self.assertEqual(control_config.placement(task), (22, 39))
            (row,) = control.time_by_thread(before, after)
            self.assertEqual((row["state_before"], row["state_after"]), ("R", "S"))
            self.assertEqual((row["cpu_ms"], row["runnable_ms"]), (0.0001, 0.00002))
            unknown = sample("unknown", "201 42 5")
            self.assertIsNone(unknown["9"].state)
            self.assertEqual(unknown["9"].processor, 39)

    def test_controller_excludes_initial_and_extra_warmup(self):
        args = control.options(
            [
                "bin",
                "--diagnostics",
                "--blocks",
                "2",
                "--warmup-ms",
                "1",
                "--repeat",
                "2",
            ]
        )
        problem = {"spec": {}, "live": [0], "legal": [[0]]}
        clocks = SimpleNamespace(
            perf_counter_ns=Mock(side_effect=[10, 40, 100, 155]),
            thread_time_ns=Mock(side_effect=[3, 8, OSError(), 12]),
        )

        def reply(worker, message):
            if message == "memory":
                return {}
            return {
                "times_ns": [1_000_000] * message["infer"],
                "values": [[1.0]],
                "losses": [],
            }

        with (
            patch.object(control_config, "time", clocks),
            patch.object(control, "call", reply),
            patch.object(control, "scheduling", return_value={}),
        ):
            result = control.measure(
                {"rust": None}, problem, "infer", args, reverse=False
            )
        profile = result["diagnostics"]
        self.assertEqual(
            profile["controller"]["rust"],
            [
                {"wall_ns": 30, "thread_cpu_ns": 5},
                {"wall_ns": 55, "thread_cpu_ns": None},
            ],
        )
        self.assertEqual(
            profile["conditions"]["rust"], [{"calls": 1, "ns": 1_000_000}] * 2
        )
        self.assertEqual(result["rust"]["blocks_ns"], [[1_000_000] * 2] * 2)

    def test_no_thread_clock_and_no_diagnostics(self):
        wall = Mock(side_effect=[10, 20])
        samples = []
        with (
            patch.object(control_config, "time", SimpleNamespace(perf_counter_ns=wall)),
            patch.object(control, "scheduling", return_value={}),
            patch.object(control, "call", return_value={"times_ns": [7]}),
        ):
            control.measure_block(None, "infer", 1, None)
            wall.assert_not_called()
            control.measure_block(None, "infer", 1, [], samples)
        self.assertEqual(samples, [{"wall_ns": 10, "thread_cpu_ns": None}])
