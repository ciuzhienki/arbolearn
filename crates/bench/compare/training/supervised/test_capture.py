"""Validate profiler boundaries and response integrity without a GPU."""

import json
import math
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture
import windows
from test_panel import recording


def sample(fits=1, steps=33):
    return json.dumps({"times_ns": [5] * fits, "traces": [[1.0] * steps] * fits})


class TraceChecks(unittest.TestCase):
    def test_columns_only_change_sequence_and_require_worker_confirmation(self):
        panel = capture.panel
        worker = Path("worker").resolve()
        expected = {
            "eager": [worker],
            "gradient": [worker, "--gradient"],
            "jax": [sys.executable, "-B", panel.PEER],
        }

        def run(stem, program, request, env):
            mode = stem.name
            self.assertEqual(program, expected[mode])
            if mode == "jax":
                self.assertIs(request["powi"], False)
                self.assertIs(
                    request["data"]["build"].get("packed_columns", False), False
                )
                head = {
                    "backend": "gpu",
                    "boundary": "group",
                    "precision": "highest",
                    "x64": False,
                    "checked_gradients": True,
                    "jit": True,
                    "powi": False,
                    "fixture": panel.fixture(request["data"])[0],
                }
            else:
                head = recording(8 if mode == "sequence" else None)
                head["gradient_graph"] = mode == "gradient"
                if mode == "sequence" and confirmed:
                    head["build"]["packed_columns"] = True
            result = {
                "params": [0] * ((12 + 1) * 7 + (7 + 1) * 3),
                "scores": [[0] * 3] * 512,
                "traces": [[math.log(3)] * panel.TIMED],
            }
            graphs = {"gradient": 32, "sequence": 4}.get(mode, 0)
            return head, result, {"graph_launches": graphs, "kernels": {"calls": 1}}

        for columns, confirmed in [(False, False), (True, True), (True, False)]:
            flag = "--rolling-columns" if columns else "--rolling"
            expected["sequence"] = [worker, flag, "8"]
            with (
                self.subTest(columns=columns, confirmed=confirmed),
                tempfile.TemporaryDirectory() as root,
            ):
                out = Path(root) / "trace"
                args = ["capture.py", str(worker), "ce", "tiny", str(out)]
                if columns:
                    args.append("--columns")
                with (
                    patch.dict(capture.os.environ, clear=True),
                    patch.object(sys, "argv", args),
                    patch.object(panel.cfg, "configure", return_value={}),
                    patch.object(panel.cfg, "check_programs"),
                    patch.object(panel, "accelerator", return_value=[]),
                    patch.object(capture, "capture", run),
                    redirect_stdout(None),
                ):
                    if columns != confirmed:
                        with self.assertRaisesRegex(ValueError, "column layout"):
                            capture.main()
                        continue
                    self.assertEqual(capture.main(), 0)
                report = json.loads((out / "profile.json").read_text())
                self.assertTrue(report["matched"])
                self.assertEqual(tuple(report["captures"]), capture.MODES)
                info = report["captures"]["sequence"]["metadata"]
                self.assertIs(info.get("packed_columns", False), columns)

    def test_columns_require_dynamic_groups_before_profiling(self):
        for width in ["1", "32"]:
            args = [
                "capture.py",
                "worker",
                "ce",
                "tiny",
                "out",
                "--width",
                width,
                "--columns",
            ]
            with (
                patch.object(sys, "argv", args),
                self.assertRaisesRegex(ValueError, "columns"),
            ):
                capture.main()

    def test_reply_count_and_completion_boundary(self):
        head = 'Reading profile... {"setup_ns":6}'
        lines = [head, sample(3), "Generating report", sample(3), sample()]
        self.assertEqual(capture.messages(lines)[0], {"setup_ns": 6})
        for broken in (
            lines[:-1],
            lines + [sample()],
            lines[:-1] + [sample(3)],
            lines[:-1] + [sample(1, 32)],
            [head, sample(), sample(3), sample()],
        ):
            with self.assertRaises(ValueError):
                capture.messages(broken)

    def test_cupti_device_events_must_fit_the_range(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.sqlite"
            with closing(sqlite3.connect(path)) as db:
                for table in ["KERNEL", "MEMCPY", "MEMSET"]:
                    key = "CUPTI_ACTIVITY_KIND_" + table
                    db.execute(f"CREATE TABLE {key} (start, end)")
                    for begin, end in [(-1, 9), (2, 1)]:
                        db.execute(f"INSERT INTO {key} VALUES (?, ?)", (begin, end))
                        db.commit()
                        with self.assertRaisesRegex(
                            ValueError, "out-of-range " + table
                        ):
                            capture.activity(path)
                        db.execute(f"DELETE FROM {key}")
                db.commit()
            counts = {
                "cudaGraphLaunch_v2": {"calls": 2},
                "cuGraphLaunch_ptsz": {"calls": 3},
                "cuGraphLaunchX": {"calls": 45},
                "cudaLaunchKernel": {"calls": 7},
            }
            with patch.object(capture, "summarize_trace", return_value={"api": counts}):
                self.assertEqual(capture.activity(path)["graph_launches"], 5)

    def test_graph_ranges_use_available_api_tables_and_separate_direct_work(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(
                """
                CREATE TABLE StringIds(id,value);
                INSERT INTO StringIds VALUES(1,'cuGraphLaunch'),(2,'cuLaunchKernel');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,graphNodeId);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (105,110,NULL),(115,120,4),(125,140,3),(141,145,0);
                """
            )
            with self.assertRaisesRegex(ValueError, "bad CUDA API"):
                windows.timeline(db)
            for name in ("RUNTIME", "DRIVER"):
                api = "CUPTI_ACTIVITY_KIND_" + name
                db.execute(f"CREATE TABLE {api}(start,end,nameId)")
                db.execute(f"INSERT INTO {api} VALUES (108,116,1),(100,101,2)")
                report = windows.timeline(db)
                self.assertEqual(report["api"][1], (8, 16, "cuGraphLaunch"))
                runs = report["kernels"]
                self.assertEqual([r["recorded"] for r in runs], [False, True, False])
                self.assertEqual(
                    runs[1],
                    {"recorded": True, "count": 2, "start": 15, "end": 40, "work": 20},
                )
                db.execute(f"DROP TABLE {api}")

    def test_range_ends_before_score_readout(self):
        args = capture.nsys_command("foo", ["process"])
        self.assertIn("--capture-range=cudaProfilerApi", args)
        self.assertIn("--capture-range-end=stop", args)
        self.assertIn("--cuda-graph-trace=node", args)
        self.assertEqual(args[-1], "process")


if __name__ == "__main__":
    unittest.main()
