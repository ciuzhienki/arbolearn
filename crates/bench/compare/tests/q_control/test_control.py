"""Control benchmark contracts. No CUDA driver, JAX or external worker required."""

import argparse
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control
import control_config
import control_profiling
import control_results as results
from control_config import ThreadSample


class Configuration(unittest.TestCase):
    def test_early_exit_reports_the_worker_status_even_before_waitpid(self):
        with (
            self.assertRaisesRegex(RuntimeError, "status 7 before replying"),
            control_config.process(
                [sys.executable, "-c", "raise SystemExit(7)"]
            ) as worker,
        ):
            control_config.read(worker)

    def test_tuning_results_are_private_to_the_build(self):
        args = control.options(["bin", "--cuda", "--reference", "peer"])
        ids = {args.program: "a" * 64, args.reference: "b" * 64}
        with (
            patch.dict(os.environ, CUBECL_ENVIRONMENT="isolated"),
            patch.object(control, "process") as start,
            patch.object(control_config, "binary_id", side_effect=ids.__getitem__),
            patch.object(os, "sched_setaffinity", create=True),
        ):
            run = control_config.configure(args, cuda=True)
            args.cubecl_environments = run["cubecl_environments"]
            for name, letter in [("rust", "a"), ("reference", "b")]:
                control.command(name, {}, args)
                self.assertEqual(
                    start.call_args.kwargs["env"]["CUBECL_ENVIRONMENT"],
                    "isolated-" + letter * 16,
                )
            self.assertEqual(os.environ["CUBECL_ENVIRONMENT"], "isolated")
            ids[args.program] = ids[args.reference]
            same = control_config.configure(args, cuda=True)
            self.assertEqual(len(set(same["cubecl_environments"].values())), 1)
            self.assertNotIn("jax_worker_sha256", run)
            args.reference = None
            ids[control_config.JAX_WORKER] = "c" * 64
            single = control_config.configure(args, cuda=True)
            self.assertEqual(single["jax_worker_sha256"], "c" * 64)
            args.jax = False
            self.assertNotIn(
                "jax_worker_sha256", control_config.configure(args, cuda=True)
            )
            self.assertEqual(
                single["cubecl_environments"], {"rust": "isolated-" + "b" * 16}
            )
            self.assertEqual(
                control_config.profile_environment(single)["CUBECL_ENVIRONMENT"],
                single["cubecl_environments"]["rust"],
            )

    def test_step_matches_live_counts_and_keeps_dense_control(self):
        step = ["bin", "--boundary", "step"]
        self.assertTrue(control.options(step).jax_compact)
        self.assertFalse(control.options([*step, "--no-jax-compact"]).jax_compact)
        self.assertFalse(control.options([*step, "--reference", "b"]).jax_compact)
        self.assertFalse(control.options(["bin"]).jax_compact)
        static = control.options(["bin", "--jax-static"])
        self.assertEqual(
            control_config.jax_options(static),
            {
                "jax_unroll": 1,
                "jax_compact": True,
                "jax_static": True,
                "jax_powi": False,
            },
        )
        self.assertFalse(
            control.options(["bin", "--jax-static", "--no-jax-compact"]).jax_compact
        )

    def test_gate_rejects_unverified_builds_and_device_mismatch(self):
        build = {"backend": "gpu", "build": {"debug_assertions": False}}
        control.check_build(build, "gpu", True)
        control.check_build({"backend": "gpu"}, "gpu", False)
        with self.assertRaisesRegex(ValueError, "device"):
            control.check_build(build, "cpu", False)
        for metadata in [{}, {"debug_assertions": True}, {"debug_assertions": 0}]:
            with self.assertRaisesRegex(ValueError, "release"):
                control.check_build(build | {"build": metadata}, "gpu", True)

    def test_signs_are_per_seed_and_start_value_is_independent(self):
        def trial(seed):
            def side(delta):
                return {
                    "quality": {"start": delta, "mean": 0.0, "q_rmse": 0.0},
                    "blocks_ns": [[4] * 100] * 15,
                }

            return {
                "spec": {"task": "lake", "method": "double", "seed": seed},
                "train": {"rust": side(-1.0), "jax": side(0.0)},
            }

        summary = results.policy_summary(map(trial, range(10)))
        group = summary["lake-double"]
        self.assertEqual(group["seeds"], 10)
        self.assertEqual(group["paired"]["start"]["p"], 1 / 1024)
        self.assertEqual(group["paired"]["mean"]["p"], 1)
        self.assertEqual(control.apply_holm(summary), ["lake-double/paired/start"])

    def test_occupancy_contributions_must_explain_the_outcome(self):
        record = {
            "rust": {"quality": {"mean": 0.1}},
            "jax": {"quality": {"mean": 0.2}},
            "policy_difference": {
                "mean_delta": -0.1,
                "states": [{"contribution": -0.12}],
                "residual": 0.02,
            },
        }
        results.check_policy_difference(record)
        record["policy_difference"]["states"].clear()
        with self.assertRaises(ValueError):
            results.check_policy_difference(record)

    def test_timing_and_trace_affinities_follow_the_same_defaults(self):
        args = argparse.Namespace(workers=None, program=Path(__file__))
        with (
            patch.dict(os.environ, {}),
            patch.object(os, "sched_getaffinity", return_value={5, 3}, create=True),
            patch.object(os, "sched_setaffinity", create=True) as setter,
        ):
            self.assertEqual(
                control_config.configure(args, cuda=True)["affinity"], [3, 5]
            )
            setter.assert_called_with(0, [3, 5])
            self.assertEqual(os.environ["RAYON_NUM_THREADS"], "2")
            self.assertEqual(
                control_config.configure(args, cuda=False)["affinity"], [3]
            )
            args.workers = 1
            self.assertEqual(control_config.configure(args, cuda=True)["affinity"], [3])
            args.workers = 3
            with self.assertRaises(SystemExit):
                control_config.configure(args, cuda=True)

    def test_only_two_modes_skip_the_input_copy(self):
        resident = {
            m for m in control_config.INFERENCE if control_config.resident_input(m)
        }
        self.assertEqual(resident, {"resident", "graph"})
        for mode, ref in (
            ("graph", "resident"),
            ("reuse", "upload"),
            ("graph-upload", "reuse"),
        ):
            args = control.options(
                [
                    "x",
                    "--reference",
                    "y",
                    "--cuda",
                    "--inference",
                    mode,
                    "--reference-inference",
                    ref,
                ]
            )
            self.assertEqual(args.reference_inference, ref)
        with self.assertRaises(ValueError):
            control_config.resident_input("unknown")

    def test_reject_incompatible_benchmark_requests_before_startup(self):
        for flags in (
            "--seed 1 1",
            "--engine graph",
            "--inference graph",
            "--inference reuse",
            "--cuda --reference-inference graph",
            "--cuda --reference-engine graph",
            "--cuda --reference x --reference-inference upload",
            "--cuda --reference x --inference graph-upload --reference-inference graph",
            "--cuda --reference x --engine schedule --reference-engine burn",
            "--reference x --reference-inference graph",
            "--jax-static --jax-unroll 0",
            "--jax-static --reference x",
            "--jax-powi --reference x",
            "--jax-cpu-dispatch inline --reference x",
            "--jax-cpu-dispatch async --cuda",
            "--jax-static --boundary step",
            "--jax-unroll -1",
            "--jax-unroll 2 --steps 1",
            "--jax-unroll 0 --boundary step",
            "--jax-unroll 0 --reference x",
            "--workers 0",
            "--batch 0",
            "--engine exclusive --cuda --boundary step",
            "--engine gradient --boundary step",
            "--engine gradient --boundary fit",
            "--cuda --engine gradient --boundary step --reference x --reference-engine graph",
            "--gate --repeat 1",
            "--gate --repeat 20 --infer-repeat 19",
            "--infer-repeat 0",
            "--warmup-ms -1",
            "--jax-compact --reference old",
            "--blocks 0",
            "--gate --repeat 20 --blocks 7 --method dqn double",
            "--gate --repeat 20 --blocks 9 --method dqn double returns",
        ):
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                control.options(["./trainer", *flags.split()])

    def test_block_profile_does_not_count_time_running_the_peer_or_warmup(self):
        windows = [
            {"1": ThreadSample("worker", i, 2 * i, 5 + i)} for i in [1, 5, 100, 106]
        ]
        details = []
        with (
            patch.object(control, "call", return_value={"times_ns": [2, 3]}) as call,
            patch.object(control, "scheduling", side_effect=windows) as stats,
        ):
            self.assertEqual(
                control.measure_block("w", "train", 2, None)["times_ns"], [2, 3]
            )
            stats.assert_not_called()
            for _ in range(2):
                control.measure_block("w", "train", 2, details)
            call.assert_called_with("w", {"train": 2})
        self.assertEqual([b[0]["slices"] for b in details], [4, 6])
        self.assertEqual([b[0]["runnable_ms"] for b in details], [8e-6, 12e-6])

    def test_clocks_bracket_only_the_worker_request_inside_the_thread_scans(self):
        events = []

        def counters(worker):
            events.append("threads")
            return {}

        def clock():
            events.append("clock")
            return 1000 + len(events)

        def reply(worker, request):
            events.append("request")
            return {"times_ns": [2, 3]}

        with (
            patch.object(control, "call", reply),
            patch.object(control, "scheduling", counters),
        ):
            control.measure_block("w", "train", 2, None, clock=clock)
            self.assertEqual(events, ["request"])
            for details in (None, []):
                events.clear()
                condition = {}
                control.measure_block(
                    "w", "train", 2, details, clock=clock, condition=condition
                )
                scan = [] if details is None else ["threads"]
                self.assertEqual(events, scan + ["clock", "request", "clock"] + scan)
                self.assertEqual(condition["sm_mhz_before"], 1001 + len(scan))
                self.assertEqual(condition["sm_mhz_after"], 1003 + len(scan))

    def test_legacy_shared_warmup_diagnostic_remains_available(self):
        flags = (
            "bin --cuda --no-isolate-workers --first-operation train "
            "--precondition-with-training --warmup 2 --warmup-ms 1100 "
            "--blocks 7 --repeat 45 --infer-repeat 51 --check-trace"
        )
        for source in ("rust", "peer", "self"):
            args = control.options([*flags.split(), "--warmup-source", source])
            report = control.measurement_settings(args)
            self.assertFalse(args.gate)
            self.assertTrue(args.check_trace)
            self.assertEqual(report["pair_unit"], "block")
            self.assertEqual(report["blocks"], 7)
            self.assertEqual(report["warmup_source"], source)
            self.assertEqual(report["calls_per_block"], {"train": 45, "infer": 51})
            self.assertEqual(
                report["timing_scope"],
                "within_process" if source == "self" else "shared_warmup_sensitivity",
            )

    def test_full_scan_expansion_never_changes_the_rust_execution_spec(self):
        args = control.options(["./trainer", "--steps", "9", "--jax-unroll", "0"])
        other = control.options(["./trainer", "--steps", "9"])
        self.assertEqual(args.jax_unroll, 0)
        self.assertEqual(
            control_config.settings(args, "lake", "double", 42),
            control_config.settings(other, "lake", "double", 42),
        )

    def test_scheduler_excludes_new_or_reset_threads(self):
        old = {
            "1": ThreadSample("cpu", 1, 10, 21, 3, 1),
            "2": ThreadSample("old", 11, 1, 2),
            "3": ThreadSample("foo", 10, 1, 3),
            "5": ThreadSample("reused", 1, 1, 1, 10, 0),
        }
        new = {
            "1": ThreadSample("cpu", 1000001, 4000010, 24, 3, 0),
            "2": ThreadSample("new", 50, 21, 5),
            "3": ThreadSample("foo", 3, 9, 9),
            "4": ThreadSample("bar", 20, 1, 4),
            "5": ThreadSample("reused", 2, 2, 2, 11, 0),
        }
        self.assertEqual(
            control.time_by_thread(old, new),
            [
                {
                    "thread": "cpu",
                    "cpu_ms": 1.0,
                    "runnable_ms": 4.0,
                    "slices": 3,
                    "last_cpu_before": 1,
                    "last_cpu_after": 0,
                }
            ],
        )

    def test_unavailable_placement_does_not_drop_the_schedstat_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / "1"
            task.mkdir()
            (task / "comm").write_text("a) b")
            (task / "schedstat").write_text("1 2 3")
            with patch.object(control_profiling, "Path", return_value=root):
                worker = argparse.Namespace(pid=1)
                for partial in (None, "3 (a) b) S 1 2", "3 (a) S " + "x " * 39):
                    if partial is not None:
                        (task / "stat").write_text(partial)
                    self.assertEqual(
                        control.scheduling(worker)["1"], ThreadSample("a) b", 1, 2, 3)
                    )
                raw = "1 (a) b) S " + " ".join(str(i) for i in range(4, 53))
                (task / "stat").write_text(raw)
                self.assertEqual(
                    control.scheduling(worker)["1"],
                    ThreadSample("a) b", 1, 2, 3, 22, 39),
                )


class Clocks(unittest.TestCase):
    def test_clock_limits_need_cuda_and_fraction(self):
        for argv in (
            ["--max-runnable-share", "nan"],
            ["--max-runnable-share", "1"],
            ["--max-runnable-share", "-0.2"],
            ["--max-clock-spread", "0"],
            ["--cuda", "--max-clock-spread", "1"],
            ["--cuda", "--max-clock-spread", "nan"],
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                control.options(["bin", *argv])

    def test_worker_must_acknowledge_requested_dispatch(self):
        default = control.measurement_settings(control.options(["bin"]))
        self.assertEqual(default["jax_cpu_dispatch"], "auto")
        for mode, requested in [("async", True), ("inline", False)]:
            args = control.options(["bin", "--jax-cpu-dispatch", mode])
            self.assertEqual(
                control.measurement_settings(args)["jax_cpu_dispatch"], mode
            )
            options = control_config.jax_options(args)
            self.assertIs(options["jax_cpu_async"], requested)
            self.assertIs(control_config.check_cpu_dispatch(args, options), requested)
            for reply in [{}, {"jax_cpu_async": not requested}]:
                with self.assertRaisesRegex(ValueError, "dispatch"):
                    control_config.check_cpu_dispatch(args, reply)

    def test_scheduling_checks_every_side_and_never_drops_a_timing(self):
        args = control.options(["bin", "--max-runnable-share", "0.2"])
        self.assertTrue(args.diagnostics)
        blocks = {
            "rust": [[{"cpu_ms": 1, "runnable_ms": 0}], []],
            "reference": [
                [{"cpu_ms": 1, "runnable_ms": 2}, {"cpu_ms": 2, "runnable_ms": 0}],
                [{"cpu_ms": 17, "runnable_ms": 3}],
            ],
        }
        case = {name: {"blocks_ns": [[10], [20]]} for name in blocks}
        absent = results.scheduling_summary(case, "reference", 0.9)
        self.assertFalse(absent["valid"])
        case["diagnostics"] = {"blocks": blocks}
        example = results.scheduling_summary(case, "reference", 0.4)
        self.assertEqual(example["reference"]["share"], [0.4, 0.15])
        self.assertFalse(example["valid"])
        self.assertEqual(example["rust"]["missing"], 1)
        blocks["rust"][1].append({"cpu_ms": 3, "runnable_ms": 0})
        case["diagnostics"] = [
            {"blocks": {k: [row[i]] for k, row in blocks.items()}} for i in range(2)
        ]
        self.assertTrue(results.scheduling_summary(case, "reference", 0.4)["valid"])
        self.assertFalse(results.scheduling_summary(case, "reference", 0.39)["valid"])
        self.assertEqual(case["reference"]["blocks_ns"], [[10], [20]])
        case["diagnostics"].pop()
        with self.assertRaisesRegex(ValueError, "paired"):
            results.scheduling_summary(case, "reference")

    def test_matched_pairs_are_a_sensitivity_check_only(self):
        def at(before, after):
            return {"sm_mhz_before": before, "sm_mhz_after": after}

        conditions = {
            "rust": [at(100, 100), at(100, 100), at(100, 100), at(100, 100)],
            "jax": [at(100, 100), at(99, 100), at(100, None), at(100, 60)],
        }
        case = {
            "rust": {"blocks_ns": [[2], [4], [5], [6]]},
            "jax": {"blocks_ns": [[2]] * 4},
        }
        self.assertEqual(results.clock_summary(case, "jax")["missing"], 4)
        case["diagnostics"] = {"conditions": conditions}
        exact = results.clock_summary(case, "jax")
        self.assertEqual(exact["matched_ratios"], {"median": 1, "p95": 1})
        self.assertEqual(exact["relative_spread"], [0, 0.01, None, 0.4])
        case["diagnostics"] = [
            {"conditions": {k: [row[i]] for k, row in conditions.items()}}
            for i in range(4)
        ]
        near = results.clock_summary(case, "jax", 0.01)
        self.assertEqual(near["matched"], 2)
        self.assertEqual(near["missing"], 1)
        self.assertEqual(near["matched_ratios"], {"median": 1.5, "p95": 1.5})
        self.assertEqual(len(case["rust"]["blocks_ns"]), 4)
        case["diagnostics"].pop()
        with self.assertRaisesRegex(ValueError, "paired"):
            results.clock_summary(case, "jax")
