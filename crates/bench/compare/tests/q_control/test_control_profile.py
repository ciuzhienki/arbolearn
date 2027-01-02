"""Profiler contracts using synthetic reports and worker replies."""

import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_config
import control_drift
import control_options
import control_profile as traces
import control_profiling

PROBLEM = {"live": [0, 2], "legal": [[1], [], [2, 0]]}


class WorkerProfiling(unittest.TestCase):
    @patch.object(control_profiling.ctypes, "CDLL")
    def test_cuda_range_owns_the_primary_context_until_stop(self, load):
        driver = load.return_value
        methods = [
            "cuDevicePrimaryCtxRetain",
            "cuCtxPushCurrent_v2",
            "cuProfilerStart",
            "cuProfilerStop",
            "cuCtxPopCurrent_v2",
            "cuDevicePrimaryCtxRelease_v2",
        ]
        for method in methods:
            getattr(driver, method).return_value = 0
        stop, sample = control_profiling.profiler()
        load.assert_called_once_with("libcuda.so.1")
        self.assertIsNone(sample)
        self.assertEqual([c[0] for c in driver.method_calls], methods[:3])
        stop()
        self.assertEqual([c[0] for c in driver.method_calls], methods)
        driver.cuDevicePrimaryCtxRetain.return_value = 17
        with self.assertRaisesRegex(RuntimeError, "driver status 17"):
            control_profiling.profiler()

    @patch.object(control_profiling.ctypes, "CDLL")
    def test_host_profiles_use_preloaded_symbols_and_heap_block_boundaries(self, load):
        lib = load.return_value
        with patch.dict(
            control_profiling.os.environ,
            MCTS_BENCH_PROFILE="worker",
            MCTS_BENCH_HEAP_BLOCK="0",
        ) as env:
            lib.ProfilerStart.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "start CPU profiling"):
                control_profiling.host_profile()
            lib.ProfilerStart.return_value = 1
            stop, sample = control_profiling.host_profile()
            self.assertIsNone(sample)
            stop()
            lib.ProfilerStop.assert_called_once_with()
            env["MCTS_BENCH_HEAP_BLOCK"] = "2"
            stop, sample = control_profiling.host_profile()
            load.assert_called_with(None)
            lib.HeapProfilerStart.assert_called_once_with(b"worker")
            for n in range(1, 6):
                sample(n)
                self.assertEqual(lib.HeapProfilerDump.call_count, 1 + n // 2)
            stop()
            lib.HeapProfilerStop.assert_called_once_with()


class SuccessorRows(unittest.TestCase):
    def test_successor_input_shapes_cover_dense_scan_and_per_step_packing(self):
        spec = {"method": "double", "steps": 3, "batch": 3, "boundary": "fit"}
        discounts = (1, 0, 1, 0, 0, 0, 0, 1, 0)
        data = {"spec": spec, "samples": [{"discount": d} for d in discounts]}
        request = {"problem": data, "jax_compact": True, "jax_unroll": 0}
        self.assertEqual(
            traces.jax_successor_rows(request),
            {
                "source": "inferred_from_replay_and_options",
                "live_by_step": [2, 0, 1],
                "input_by_step": [2, 2, 2],
                "live_per_fit": 3,
                "input_per_fit": 6,
                "padding_per_fit": 3,
            },
        )
        request.update(jax_unroll=1, jax_static=True)
        self.assertEqual(traces.jax_successor_rows(request)["input_by_step"], [2, 0, 1])
        request["jax_compact"] = False
        self.assertEqual(traces.jax_successor_rows(request)["input_by_step"], [3, 3, 3])
        request.update(jax_static=False, jax_compact=True)
        spec["boundary"] = "step"
        self.assertEqual(traces.jax_successor_rows(request)["padding_per_fit"], 0)
        data["samples"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete replay"):
            traces.jax_successor_rows(request)

    def test_full_step_closed_replay_and_supervised_returns(self):
        spec = {"method": "dqn", "steps": 2, "batch": 2}
        data = {"spec": spec, "samples": [{"discount": d} for d in (1, 1, 0, 0)]}
        request = {"problem": data, "jax_compact": True}
        self.assertEqual(traces.jax_successor_rows(request)["input_by_step"], [2, 2])
        data["samples"] = [{"discount": 0}] * 4
        self.assertEqual(traces.jax_successor_rows(request)["input_per_fit"], 0)
        request["jax_compact"] = False
        self.assertEqual(traces.jax_successor_rows(request)["padding_per_fit"], 4)
        spec["method"] = "returns"
        self.assertEqual(traces.jax_successor_rows(request)["input_by_step"], [0, 0])

    def test_only_training_reports_add_shape_estimates_to_profile_metadata(self):
        header = {
            "backend": "gpu",
            "host_head": [2, 3],
            "problem": PROBLEM
            | {
                "samples": [{"discount": 1}, {"discount": 0}],
            },
        }
        with (
            patch.object(traces.subprocess, "run") as setup,
            patch.object(traces, "counters") as counters,
            tempfile.TemporaryDirectory() as tmp,
        ):
            flags = ["--program", "bin", "--output", tmp + "/p", "--memory", "--jax"]
            flags.extend(["--method", "dqn", "--steps", "1", "--batch", "2"])
            for operation in ("train", "infer"):
                opts = [*flags, "--jax-static", "--operation", operation]
                args = traces.options(opts)
                header["problem"]["spec"] = traces.settings(
                    args, args.task, args.method, args.seed
                )
                setup.return_value.stdout = json.dumps(header)
                traces._capture(args, {})
                _, execution, _, _, problem = counters.call_args.args
                self.assertNotIn("jax_successor_rows", problem)
                if operation == "train":
                    rows = execution["jax_successor_rows"]
                    self.assertEqual(rows["input_per_fit"], 1)
                else:
                    self.assertNotIn("jax_successor_rows", execution)


class Trace(unittest.TestCase):
    def test_gradient_workers_agree_on_fit_and_keep_step_reports_distinct(self):
        timer = ["bin", "--cuda", "--engine", "gradient"]
        profiler = ["--program", "bin", "--output", "p", "--engine", "gradient"]
        self.assertEqual(control_drift.options(timer).boundary, "fit")
        self.assertEqual(traces.options(profiler).boundary, "fit")
        self.assertEqual(control_options.options(timer).boundary, "fit")
        runs = []
        for boundary in ("fit", "step"):
            flags = ["--boundary", boundary]
            args = control_options.options(timer + flags)
            self.assertEqual(args.jax_compact, boundary == "step")
            self.assertEqual(traces.options(profiler + flags).boundary, boundary)
            spec = control_config.settings(args, "lake", "double", 41)
            runs.append({"problem": {"spec": spec}, "weights": [1.0]})
        fit, step = runs
        with self.assertRaisesRegex(ValueError, "execution contract"):
            control_config.validate_reference(fit, step, "gradient", "resident")
        with self.assertRaisesRegex(ValueError, "requested replay"):
            control_config.replay_metadata(step, fit["problem"]["spec"])
        new, old = map(control_config.replay_metadata, runs)
        self.assertEqual(new["workload_sha256"], old["workload_sha256"])
        self.assertNotEqual(new["replay_sha256"], old["replay_sha256"])

    def test_driver_allocations_fold_initial_snapshots_and_do_not_invent_a_peak(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE CUDA_GPU_MEMORY_USAGE_EVENTS(
                    start INTEGER, memKind INTEGER, memoryOperationType INTEGER, bytes INTEGER
                );
                INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES
                    (0,2,0,400),(0,2,1,300),(0,1,0,20),(5,2,0,15),
                    (6,2,0,250),(6,2,1,100),(9,2,1,250),(10,1,1,20),
                    (0,4,1,100),(4,3,7,90),(7,0,0,NULL),(8,5,1,-100);
            """)
            result = traces.allocation_events(db)
        self.assertEqual(
            result["device"],
            {
                "initial_bytes": 100,
                "allocated_bytes": 265,
                "freed_bytes": 350,
                "peak_bytes": 265,
                "final_bytes": 15,
                "complete": True,
            },
        )
        self.assertEqual(result["pinned"]["peak_bytes"], 20)
        self.assertEqual(result["pinned"]["final_bytes"], 0)
        for name in ("managed", "array", "pageable", "device_static"):
            self.assertIsNone(result[name]["peak_bytes"])
            self.assertIsNone(result[name]["final_bytes"])
            self.assertFalse(result[name]["complete"])

    def test_workload_identity_excludes_execution_but_keeps_the_update_rule(self):
        def identity(weights=(1.0,), actions=(0, 1), **changes):
            spec = {
                "engine": "burn",
                "boundary": "fit",
                "inference": "resident",
                "method": "double",
                "rate": 0.01,
            }
            spec.update(changes)
            problem = {"spec": spec, "actions": actions}
            return control_config.replay_metadata(
                {"problem": problem, "weights": weights}
            )

        original = identity()
        for other in (
            identity(engine="schedule"),
            identity(boundary="step"),
            identity(inference="upload"),
        ):
            self.assertNotEqual(original["replay_sha256"], other["replay_sha256"])
            self.assertEqual(original["workload_sha256"], other["workload_sha256"])
        for other in (
            identity(rate=0.02),
            identity(method="dqn"),
            identity(actions=(1, 0)),
            identity(weights=(1.01,)),
            identity(extra=True),
        ):
            self.assertNotEqual(original["workload_sha256"], other["workload_sha256"])

    def test_effective_configuration_and_exact_input_identity_survive_profiling(self):
        spec = {"rate": 0.01, "engine": "graph", "batch": 11}
        header = {"problem": {"spec": spec}, "weights": [1.0, -1.5]}
        requested = {"engine": "graph", "batch": 11}
        actual = control_config.replay_metadata(header, requested)
        self.assertEqual(actual["spec"], spec)
        self.assertEqual(actual, control_config.replay_metadata(header, spec))
        header["weights"][0] = 1.00001
        self.assertNotEqual(
            actual["replay_sha256"],
            control_config.replay_metadata(header, requested)["replay_sha256"],
        )
        with self.assertRaisesRegex(ValueError, "worker did not honor"):
            control_config.replay_metadata(header, {"engine": "burn"})

    def test_transfer_checks_reject_deferred_heads_and_incomplete_reads(self):
        header = {
            "problem": PROBLEM
            | {
                "features": [[0.0] * 5] * 3,
                "spec": {"inference": "graph-upload", "steps": 7},
            },
            "model_transfer": False,
            "weights": [2.0, 3.0],
        }
        with self.assertRaisesRegex(ValueError, "rebuild"):
            control_config.require_host_result(header)
        header["host_head"] = [2, 3]

        def traffic(upload, download):
            return {
                "transfers": {"htod": {"bytes": upload}, "dtoh": {"bytes": download}}
            }

        for a, b in [(80, 0), (80, 24), (40, 48)]:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                traces.payload(traffic(a, b), header, "infer", 2)
        self.assertEqual(
            traces.payload(traffic(80, 48), header, "infer", 2)["extra_bytes"],
            {"dtoh": 0, "htod": 0},
        )
        header["problem"]["spec"]["inference"] = "resident"
        self.assertEqual(
            traces.payload(traffic(0, 48), header, "infer", 2)["required_bytes"][
                "htod"
            ],
            0,
        )
        self.assertEqual(
            traces.payload(traffic(0, 56), header, "train", 2)["extra_bytes"]["dtoh"], 0
        )
        for operation, size in [("infer", 48), ("train", 56)]:
            with self.assertRaisesRegex(ValueError, "unexpected host upload"):
                traces.payload(traffic(4, size), header, operation, 2)
            cold = traces.payload(traffic(4, size), header, operation, 2, cold=True)
            self.assertEqual(cold["extra_bytes"]["htod"], 4)
        header["model_transfer"] = True
        with self.assertRaisesRegex(ValueError, "incomplete"):
            traces.payload(traffic(16, 72), header, "train", 2)
        self.assertEqual(
            traces.payload(traffic(16, 92), header, "train", 2)["extra_bytes"]["dtoh"],
            4,
        )

    def test_extract_setup_from_noisy_nsight_log(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "trace.log"
            log.write_text("profiling\n")
            with self.assertRaisesRegex(ValueError, "missing Rust"):
                traces.trace_header(log)
            data = {
                "problem": PROBLEM,
                "weights": [0.0],
                "host_head": [2, 3],
            }
            log.write_text("status\noutput " + json.dumps(data) + "\n[done]\n")
            self.assertEqual(traces.trace_header(log), data)

    def test_one_large_download_cannot_substitute_for_step_completion(self):
        spec = {"steps": 3, "boundary": "fit"}
        header = {
            "problem": PROBLEM | {"spec": spec},
            "host_head": [2, 3],
            "model_transfer": False,
        }
        transfer = {"calls": 2, "bytes": 24}
        report = {"transfers": {"dtoh": transfer}}
        traces.payload(report, header, "train", 2)
        spec["boundary"] = "step"
        with self.assertRaisesRegex(ValueError, "6 dtoh"):
            traces.payload(report, header, "train", 2)
        transfer["calls"] = 6
        traces.payload(report, header, "train", 2)

    def test_heap_dumps_separate_allocated_and_live_bytes(self):
        row = traces.heap_header(
            "heap profile:     321: 23456 [ 1024: 102400] @ heapprofile"
        )
        self.assertEqual(
            row,
            {
                "live_objects": 321,
                "live_bytes": 23456,
                "allocated_objects": 1024,
                "allocated_bytes": 102400,
            },
        )
        with self.assertRaises(ValueError):
            traces.heap_header("empty")

    def test_coverage_uses_the_union_even_on_overlapping_streams(self):
        self.assertEqual(
            traces.coverage([(18, 20), (3, 5), (8, 14), (4, 9), (10, 11)]), (13, [4])
        )
        self.assertEqual(traces.coverage([]), (0, []))
        with self.assertRaises(ValueError):
            traces.coverage([(2, 1)])

    def test_count_graph_launch_and_replayed_nodes_separately(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
                INSERT INTO StringIds VALUES (1,'cuGraphLaunch'),(2,'gemm'),(3,'cuEventSynchronize'),
                     (4,'cudaMallocAsync_v11020'),(5,'cuModuleLoadData'),(6,'cuLaunchHostFunc');
                CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER(start INTEGER, end INTEGER, nameId INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (1,4,1),(1000000,1000020,3),(1,6,4),(10,13,5),(18,21,6);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER, shortName INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (4,20,2),(18,32,2);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2,6,1,128),(40,42,2,8),(25,27,8,4);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start INTEGER, end INTEGER,bytes INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (7,9,16);
                """)
            report = traces.summarize_trace(path)
            with closing(sqlite3.connect(path)) as db:
                db.executescript(
                    "UPDATE CUPTI_ACTIVITY_KIND_DRIVER SET nameId=99 WHERE nameId=3;"
                )
            with self.assertRaisesRegex(ValueError, "unnamed CUDA API"):
                traces.summarize_trace(path)
        self.assertIsNone(report["driver_memory"])
        self.assertIsNone(report["graph_nodes"])
        self.assertIsNone(report["synchronization"])
        self.assertEqual(report["kernels"]["calls"], 2)
        self.assertEqual(report["gpu_span_ms"], 40 / 1e6)
        self.assertEqual(report["gpu_busy_ms"], 32 / 1e6)
        self.assertEqual(report["gpu_idle"]["total_ms"], 8 / 1e6)
        self.assertEqual(report["host_gaps_over_500us"]["calls"], 1)
        self.assertEqual(report["transfers"]["dtoh"], {"calls": 1, "bytes": 8, "ns": 2})
        self.assertEqual(report["transfers"]["memset"]["bytes"], 16)
        for name in ("launch", "host_callback", "synchronize", "allocate", "module"):
            self.assertEqual(report["api_groups"][name]["calls"], 1)

    def test_graph_node_ids_and_waits_do_not_extend_gpu_busy_time(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nodes.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES (1,'cuGraphLaunch'),(2,'gemm'),(3,'cudaHostAlloc');
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, end, nameId);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1,3,1),(9,11,1),(0,2,3);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, shortName, graphNodeId);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (3,6,2,42),(11,14,2,42),(15,17,2,NULL);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start, end, copyKind, bytes, graphNodeId);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (6,7,8,4,43),(7,8,2,4,0);
                CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION(start, end, syncType);
                INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (2,18,1),(6,16,2);
                """)
            report = traces.summarize_trace(path)
        self.assertEqual(report["api_groups"]["allocate"]["calls"], 1)
        self.assertEqual(report["host_api_busy_ms"], 5 / 1e6)
        self.assertEqual(report["gpu_busy_ms"], 10 / 1e6)
        self.assertEqual(report["synchronization"]["event"]["total_ms"], 16 / 1e6)
        self.assertEqual(report["synchronization"]["stream_wait_event"]["calls"], 1)
        self.assertEqual(report["kernels"]["calls"], 3)
        self.assertEqual(
            report["graph_nodes"]["kernel"], {"calls": 2, "distinct_ids": 1}
        )
        self.assertEqual(report["graph_nodes"]["memcpy"]["calls"], 1)

    def test_graph_intervals_cannot_be_reported_as_kernel_busy_time(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "whole.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
                INSERT INTO StringIds VALUES (1,'cuGraphLaunch');
                CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER(start INTEGER, end INTEGER, nameId INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (1,2,1),(98,99,1);
                CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start INTEGER, end INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (4,32),(100,115);
                CREATE TABLE TARGET_INFO_SESSION_START_TIME(utcEpochNs INTEGER);
                INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES(1000);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER, end INTEGER, copyKind INTEGER, bytes INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (33,37,2,8),(120,123,2,8);
                """)
            with self.assertRaisesRegex(ValueError, "whole-graph"):
                traces.summarize_trace(path)
            samples = [(1003, 1005, 1400), (1010, 1015, 1500), (1113, 1119, 1200)]
            report = traces.summarize_trace(path, samples, whole_graph=True)
            self.assertEqual(report["graphs"]["calls"], 2)
            self.assertEqual(report["graphs"]["total_ms"], 43 / 1e6)
            self.assertEqual(report["gpu_span_ms"], 119 / 1e6)
            self.assertEqual(report["transfers"]["dtoh"]["bytes"], 16)
            self.assertEqual(report["graph_clocks"], [{"ms": 11 / 1e6, "sm_mhz": 1500}])
            for k in (
                "kernel_breakdown",
                "gpu_busy_ms",
                "gpu_idle",
                "kernels",
                "graph_nodes",
            ):
                self.assertNotIn(k, report)

    def test_sparse_report_is_not_a_zero_latency_run(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.sqlite"
            path.touch()
            with self.assertRaises(ValueError):
                traces.summarize_trace(path)

    def test_gap_table_requires_node_activity_and_checks_both_gpu_totals(self):
        import control_gaps

        trace = {"scope": "warm", "operation": "train", "gpu_span_ms": 5}
        with self.assertRaisesRegex(ValueError, "node trace"):
            list(control_gaps.observations(trace, None))
        trace.update(kernels={"calls": 1}, gpu_busy_ms=2, gpu_idle={"total_ms": 2})
        with self.assertRaisesRegex(ValueError, "GPU activity"):
            list(control_gaps.observations(trace, None))
        trace.update(gpu_span_ms=4, kernel_breakdown={"gemm": {"calls": 1}})
        trace["graph_nodes"] = {"kernel": {"calls": 2}}
        with self.assertRaisesRegex(ValueError, "graph kernel count"):
            list(control_gaps.observations(trace, None))
