"""Public CPU-only checks for the fixed CUDA screening protocol."""

import contextlib
import copy
import itertools
import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build
import collect
import design as d
import results
import review
import runtime


def fixture(job, graph=60):
    _, mode, n, calls = job
    return {
        "math": mode,
        "rows": n,
        "panel_rows": 256,
        "plan": [0, 3, 1024],
        "routes": d.ROUTES,
        "orders": d.ORDERS,
        "setup_ns": {
            "load": 999,
            "direct": 999,
            "reserve": 50,
            "eager": 50,
            "capture": 60,
            "graph": 60,
        },
        "trials": [[start, order, [100, 120, graph]] for start, order in calls],
        "scores": {str(s): [0] * (66 * n) for s, _ in calls},
    }


REFERENCE = [[0.0] * 66] * 2


class HostGraph(unittest.TestCase):
    def test_restored_sources_match_compiled_hook(self):
        worker = d.load(d.HERE / "worker.json")
        with tempfile.TemporaryDirectory() as tmp:
            target = build.stage(Path(tmp), worker)
            self.assertEqual(d.sha(target.with_name("Cargo.lock")), worker["lock"])
            self.assertNotIn("[[example]]", target.read_text())
            with self.assertRaises(FileExistsError):
                build.stage(Path(tmp), worker)

    def test_order_balance_per_window_and_time_block(self):
        self.assertEqual(
            set(map(tuple, d.ORDERS)), set(itertools.permutations(range(3)))
        )
        self.assertEqual(
            set(d.schedule()), set(itertools.product(range(3), d.MATH, d.SIZES))
        )
        self.assertEqual(len(d.schedule()), 24)
        total = 0
        for _, _, n, calls in d.plan():
            windows = {start for start, _ in calls}
            self.assertEqual(
                (min(windows), max(windows), len(windows)), (0, 256 - n, 6)
            )
            self.assertCountEqual(
                map(tuple, calls), itertools.product(windows, range(6))
            )
            for k in range(0, 36, 6):
                group = calls[k : k + 6]
                self.assertEqual({x for x, _ in group}, windows)
                self.assertEqual({y for _, y in group}, set(range(6)))
            total += 3 * n * (len(calls) + 1)
        self.assertEqual(total, 109890)

    def test_shape_clock_and_scores(self):
        job = d.plan()[0]
        ok = fixture(job)
        self.assertEqual(review.validate(ok, job, REFERENCE), 0)
        for bad in (0x7F800000, 0x7FC00000, 0x40000000, -1, True):
            raw = copy.deepcopy(ok)
            raw["scores"]["0"][-1] = bad
            with self.assertRaises(ValueError):
                review.validate(raw, job, REFERENCE)
        for change in (
            lambda v: v["scores"].pop("0"),
            lambda v: v["scores"]["0"].__setitem__(7, 0x3F800000),
            lambda v: v["trials"].pop(),
            lambda v: v["trials"].reverse(),
            lambda v: v["trials"][0][2].__setitem__(1, 0),
            lambda v: v["setup_ns"].pop("graph"),
        ):
            raw = copy.deepcopy(ok)
            change(raw)
            with self.assertRaises(ValueError):
                review.validate(raw, job, REFERENCE)
        with self.assertRaises(ValueError):
            json.loads('{"a":1,"a":2}', object_pairs_hook=review.unique)

    def test_payback_and_reversal(self):
        job = d.plan()[0]
        run = fixture(job)
        self.assertEqual(results.payback(run, 2, 1), 2)
        self.assertEqual(results.payback(run, 2, 0), 6)
        self.assertIsNone(results.payback(run, 1, 0))
        fixed = results.compare([run] * 3, 2, 1)
        direct = results.compare([run] * 3, 2, 0)
        self.assertEqual(results.screen(fixed, direct), "by32")
        for capture, label in ((1200, "by128"), (8000, "warm")):
            run["setup_ns"]["capture"] = capture
            self.assertEqual(
                results.screen(fixed, results.compare([run] * 3, 2, 0)), label
            )
        slower = fixture(job, graph=105)
        rejected = results.compare([run, run, slower], 2, 0)
        self.assertLess(rejected["ratio"], 0.90)
        self.assertEqual(results.screen(fixed, rejected), "hold")
        for _, order, ns in run["trials"]:
            if order == 3:
                ns[2] = 100
        ordered = results.compare([run] * 3, 2, 0)
        self.assertEqual(ordered["p95_ns"], ordered["baseline_p95_ns"])
        self.assertEqual(ordered["passes"], 0)
        self.assertLess(ordered["ratio"], 0.90)

    def test_stalls_can_pass_and_order_effects_are_bounded(self):
        runs = [fixture(d.plan()[0], graph=101) for _ in range(3)]
        for i, run in enumerate(runs):
            for _, _, ns in run["trials"][2 * i : 2 * i + 2]:
                ns[0] = 400
        pair = results.compare(runs, 2, 0)
        self.assertEqual(pair["passes"], 1)
        self.assertEqual(pair["slower"], 102)
        self.assertGreater(pair["median_ns"], pair["baseline_median_ns"])
        orders = [pair[f"order{i}"] for i in range(6)]
        for key in ("before_ratio", "after_ratio"):
            self.assertLessEqual(min(orders), pair[key])
            self.assertLessEqual(pair[key], max(orders))

    def test_environment_and_device(self):
        with patch.dict(
            os.environ,
            {"HOME": "/test", "LD_LIBRARY_PATH": "/lib", "CUDNN_LOGLEVEL_DBG": "3"},
            clear=True,
        ):
            self.assertNotIn("CUDNN_LOGLEVEL_DBG", runtime.environment())
            for name in (
                "CUDA_LAUNCH_BLOCKING",
                "LD_PRELOAD",
                "LD_AUDIT",
                "CUDA_VISIBLE_DEVICES",
            ):
                with patch.dict(os.environ, {name: "1"}), self.assertRaises(ValueError):
                    runtime.environment()
        for devices, compute in ((1, 1), (0, 0), (2, 0)):
            with self.assertRaises(ValueError):
                runtime.exclusive({"devices": devices, "compute": compute})
        with self.assertRaises(TimeoutError):
            collect.terminate(signal.SIGALRM, None)
        with self.assertRaises(InterruptedError):
            collect.terminate(signal.SIGTERM, None)

    def test_timeout_kills_and_reaps_before_unwinding(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runtime, "environment", return_value={}),
            patch.object(collect.subprocess, "Popen") as launch,
            patch.object(collect.os, "wait4", side_effect=TimeoutError),
            patch.object(signal, "alarm") as alarm,
            self.assertRaises(TimeoutError),
        ):
            child = launch.return_value.__enter__.return_value
            child.returncode = None
            collect.run("fixture", 1, Path(tmp))
        child.kill.assert_called_once()
        launch.return_value.__exit__.assert_called_once()
        self.assertEqual(
            [record.args for record in alarm.call_args_list], [(runtime.TIMEOUT,), (0,)]
        )

    def test_monitor_absence_and_interrupted_record(self):
        with patch.object(collect.subprocess, "Popen", side_effect=FileNotFoundError()):
            status = {}
            with collect.sampling(1, status):
                pass
            self.assertEqual(status["monitor"]["state"], "unavailable")

        def interrupt(_binary, _cpu, job):
            d.write(job / "results.json", b"partial")
            raise InterruptedError

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(d, "features", return_value=b"fake"),
            patch.object(collect, "register", return_value={"source": "fixture"}),
            patch.object(collect, "sampling", return_value=contextlib.nullcontext()),
            patch.object(runtime, "idle", return_value={"devices": 1, "compute": 0}),
            patch.object(collect, "run", side_effect=interrupt),
        ):
            folder = Path(tmp)
            out = folder / "records"
            with self.assertRaises(InterruptedError):
                collect.collect(folder / "worker", folder, out, 1, 2, False)
            self.assertEqual(d.load(out / "jobs.json"), d.jobs())
            self.assertEqual((out / "00.json").read_bytes(), b"partial")
            self.assertEqual(
                d.load(out / "status.json")["failure"],
                {"job": 0, "error": "InterruptedError"},
            )

    def test_first_worker_failure_is_retained_without_a_retry(self):
        def failure(_binary, _cpu, job):
            d.write(job / "stdout", str(job).encode())
            return {"exit": 1, "passed": False}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(d, "features", return_value=b"fake"),
            patch.object(collect, "register", return_value={"source": "fixture"}),
            patch.object(collect, "sampling", return_value=contextlib.nullcontext()),
            patch.object(runtime, "idle", return_value={"devices": 1, "compute": 0}),
            patch.object(collect, "run", side_effect=failure) as worker,
        ):
            folder = Path(tmp)
            out = folder / "records"
            with self.assertRaisesRegex(ValueError, "failed worker 0"):
                collect.collect(folder / "worker", folder, out, 1, 2, False)
            worker.assert_called_once()
            self.assertFalse(d.load(out / "status.json")["complete"])
            self.assertNotIn(tmp, (out / "failure.txt").read_text())
            with self.assertRaises(FileExistsError):
                collect.collect(folder / "worker", folder, out, 1, 2, False)
            worker.assert_called_once()

    def test_complete_review_and_cross_restart_mismatch(self):
        build = {
            "source": "fixture",
            "rustc": "test",
            "binary": "x",
            "rustflags": {},
            "checked": True,
        }
        idle = {"devices": 1, "compute": 0}
        claim = {
            "source": "fixture",
            "fresh": True,
            "compiler": "test",
            "binary": "x",
            "build": d.digest(d.canonical(build)),
            "timeout_s": runtime.TIMEOUT,
            "before": idle,
            "environment": runtime.ENV,
            "libraries": runtime.LIBS,
            "start": 1,
            "plan": d.digest(d.canonical(d.plan())),
            "features": "x",
            "cpu": [1, 0, 1],
            "sampler": [2, 0, 2],
            "utc_ns": 1,
            "board": {"memory.total": "6000"},
        }
        runs = [
            {
                "exit": 0,
                "passed": True,
                "start": (i + 1) * 100000,
                "stop": (i + 2) * 100000,
                "wall_ns": 100000,
                "cpu_ns": 30000,
                "rss_kib": 8000,
            }
            for i in range(24)
        ]
        status = {
            "runs": runs,
            "features_ns": 1,
            "write_ns": 2,
            "complete": True,
            "samples": [
                [170000, "0, 120, 30, 500"],
                [170001, "N/A"],
                [170002, "0, nan, 30, 500"],
            ],
            "monitor": {"state": "exited", "exit": 1},
            "after": idle,
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                d, "identity", return_value=("fixture", {"features_sha256": "x"})
            ),
            patch.object(d, "features"),
            patch.object(d.forward, "reference", return_value=REFERENCE),
        ):
            folder = Path(tmp)
            d.save(folder / "claim.json", claim)
            d.save(folder / "status.json", status)
            d.save(folder / "build.json", build)
            d.save(folder / "jobs.json", d.jobs())
            with self.assertRaisesRegex(ValueError, "wrong review mode"):
                review.rebuild(folder, folder, False)
            with self.assertRaisesRegex(ValueError, "wrong review mode"):
                runtime.verify({**claim, "fresh": False}, {}, True, folder)
            with self.assertRaisesRegex(ValueError, "fresh build receipt"):
                runtime.verify({**claim, "build": "changed"}, {}, True, folder)
            for i, job in enumerate(d.plan()):
                d.save(folder / f"{i:02}.json", fixture(job))
            tables = review.rebuild(folder, folder, True)
            self.assertEqual(len(tables["screen.tsv"].splitlines()), 9)
            self.assertIn(b"exited\t3\t1\t2\t23", tables["resources.tsv"])
            self.assertEqual(review.resources({**status, "samples": []}, claim), [])
            broken = copy.deepcopy(status)
            broken["runs"][0]["stop"] -= 1
            with self.assertRaisesRegex(ValueError, "duration"):
                review.resources(broken, claim)
            raw = d.load(folder / "23.json")
            raw["scores"]["0"][0] = 1
            (folder / "23.json").write_bytes(d.canonical(raw))
            with self.assertRaisesRegex(ValueError, "across restarts"):
                review.rebuild(folder, folder, True)
        status["runs"][0]["exit"] = 1
        with self.assertRaisesRegex(ValueError, "worker failed"):
            review.resources(status, claim)


if __name__ == "__main__":
    unittest.main()
