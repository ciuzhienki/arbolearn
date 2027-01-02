"""Compilation and optimized HLO contracts for control runs."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_config
import control_profile as traces

PROBLEM = {"live": [0, 2], "legal": [[1], [], [2, 0]]}


class Compilation(unittest.TestCase):
    def test_reject_incompatible_profile_requests_before_running_a_worker(self):
        for flags in (
            ["--engine", "graph", "--compilations"],
            ["--inference", "graph-upload", "--compilations"],
            ["--compilations", "--sample-clocks"],
            ["--hlo"],
            ["--jax", "--hlo", "--sample-clocks"],
            ["--jax", "--hlo", "--engine", "schedule"],
            ["--jax", "--hlo", "--operation", "infer"],
            ["--jax", "--hlo", "--boundary", "step"],
            ["--gemm-symbol", "gemm,,gemv"],
            ["--whole-graph", "--engine", "graph", "--cold"],
        ):
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                traces.options(["--program", "binary", "--output", "out", *flags])

    def test_nsight_checks_the_measured_jax_worker_for_resident_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            flags = "--jax --method returns --steps 4 --group-steps 2 --repeat 2"
            args = traces.options(
                ["--program", "bin", "--output", tmp + "/p", *flags.split()]
            )
            spec = traces.settings(args, args.task, args.method, args.seed)
            replay = {
                "backend": "gpu",
                "build": {},
                "weights": [],
                "host_head": [2, 3],
                "problem": PROBLEM | {"spec": spec},
                "model_transfer": False,
            }

            def invoke(command, **kwargs):
                if command == ["nsys", "--version"]:
                    return subprocess.CompletedProcess(command, 0, "Nsight Systems test\n")
                if command[0] == "nvidia-smi":
                    return subprocess.CompletedProcess(command, 0, "Test GPU, driver\n")
                if command[0] != "nsys":
                    return subprocess.CompletedProcess(command, 0, json.dumps(replay))
                print("profile ", json.dumps(reply), file=kwargs["stdout"])

            transfers = {"dtoh": {"calls": 4, "bytes": 32}}
            with (
                patch.object(traces.subprocess, "run", side_effect=invoke),
                patch.object(
                    traces, "summarize_trace", return_value={"transfers": transfers}
                ),
            ):
                gpu = {"setup_ns": 123, "jax": "test", "backend": "gpu"}
                for name, reply, reason in (
                    ("cpu", gpu | {"backend": "cpu"}, "backend"),
                    ("defer", gpu | {"defer_losses": True}, "loss synchronization"),
                    ("missing", {}, "missing JAX"),
                    ("invalid", gpu | {"jax": ""}, "version"),
                ):
                    args.output = Path(tmp) / name
                    with (
                        self.subTest(name=name),
                        self.assertRaisesRegex(ValueError, reason),
                    ):
                        traces._capture(args, {})
                reply = gpu
                args.output = Path(tmp) / "gpu"
                result = traces._capture(args, {})
                self.assertEqual(result["jax_version"], "test")
                self.assertEqual(result["accelerator"], ["Test GPU, driver"])
                self.assertEqual(result["profiler"], "Nsight Systems test")

    def test_hlo_uses_the_replay_and_worker_settings_without_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = traces.options(
                [
                    "--program",
                    "binary",
                    "--output",
                    tmp + "/fit",
                    "--cpu",
                    "--jax",
                    "--hlo",
                    "--jax-cpu-dispatch",
                    "inline",
                    "--method",
                    "returns",
                    "--steps",
                    "1",
                ]
            )
            spec = traces.settings(args, args.task, args.method, args.seed)
            record = {
                "problem": PROBLEM | {"spec": spec},
                "host_head": [2, 3],
                "weights": [],
            }
            setup = subprocess.CompletedProcess([], 0, json.dumps(record))
            reply = {"backend": "cpu", "jax_cpu_async": False, "jax": "test"}
            hlo = {"text": "HloModule fit"}
            with (
                patch.object(traces.subprocess, "run", return_value=setup),
                patch.object(
                    traces, "process", return_value=contextlib.nullcontext(None)
                ),
                patch.object(
                    traces, "call", side_effect=[reply, hlo, reply, hlo]
                ) as send,
            ):
                result = traces._capture(args, {})
                self.assertEqual(send.call_args.args[1], "hlo")
                self.assertEqual(result["scope"], "optimized_hlo")
                path = Path(tmp) / "fit.hlo"
                self.assertEqual(result["hlo_sha256"], control_config.binary_id(path))
                self.assertEqual(path.read_text(), hlo["text"])
                self.assertFalse(result["jax_cpu_async"])
                self.assertEqual(result["spec"], spec)
                with self.assertRaises(FileExistsError):
                    traces._capture(args, {})

    def test_cpu_compile_counts_need_jax_and_a_verified_worker(self):
        flags = ["--program", "binary", "--output", "out", "--cpu", "--compilations"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            traces.options(flags)
        args = traces.options([*flags, "--jax", "--jax-cpu-dispatch", "inline"])
        header = {"backend": "cpu", "jax_cpu_async": False}
        with (
            patch.object(traces, "call", return_value=header),
            patch.object(traces, "replay_metadata", side_effect=lambda *a: {}),
        ):
            self.assertFalse(
                traces.begin_worker(args, None, {}, {"spec": {}})["jax_cpu_async"]
            )
            header["jax_cpu_async"] = True
            with self.assertRaisesRegex(ValueError, "confirm"):
                traces.begin_worker(args, None, {}, {"spec": {}})
            header["backend"] = "gpu"
            with self.assertRaisesRegex(ValueError, "backend"):
                traces.begin_worker(args, None, {}, {"spec": {}})

    def test_compiler_events_merge_confirmed_and_requested_cpu_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            flags = [
                "--program",
                "binary",
                "--output",
                tmp + "/trace",
                "--cpu",
                "--jax",
                "--compilations",
                "--jax-cpu-dispatch",
                "inline",
            ]
            args = traces.options(flags)

            @contextlib.contextmanager
            def worker(program, env, stderr):
                self.assertEqual(env["JAX_LOG_COMPILES"], "1")
                yield stderr

            def reply(w, request):
                if request.get("train") == 1:
                    w.write(b"Finished XLA compilation\n")
                    w.flush()
                return {"backend": "cpu", "jax_cpu_async": False, "jax": "test"}

            with (
                patch.object(traces, "process", worker),
                patch.object(traces, "call", reply),
                patch.object(traces, "replay_metadata", return_value={}),
            ):
                report = traces.compilations(
                    args, {"jax_cpu_async": False}, {}, [], {"replay": True}
                )
            self.assertEqual(report["compiler_events"]["first_fit"], 1)
            self.assertEqual(report["jax_version"], "test")
            self.assertFalse(report["jax_cpu_async"])
            self.assertEqual(report["device"], "cpu")

    def test_rust_recompilation_is_counted_once_in_each_completed_stage(self):
        marker = b"[START_KERNEL_COMPILATION]"

        @contextlib.contextmanager
        def worker(program, env, stderr):
            self.assertEqual(env["CUBECL_DEBUG_LOG"], "stderr")
            yield stderr
            stderr.write(marker)
            stderr.flush()

        # Split markers across both an I/O chunk and a worker reply.
        records = iter(
            (b"x" * 65535 + marker, marker, marker * 2 + marker[:4], marker[4:])
        )

        def reply(log, request):
            log.write(next(records))
            log.flush()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(traces, "process", worker),
            patch.object(traces, "begin_worker", return_value={}),
            patch.object(traces, "call", reply),
        ):
            args = traces.options(
                ["--program", "bin", "--output", tmp + "/run", "--compilations"]
            )
            report = traces.compilations(args, {}, {}, [], None)
        self.assertEqual(
            report["compiler_events"],
            {
                "setup": 0,
                "infer": 1,
                "first_fit": 1,
                "warmup": 2,
                "repeat": 1,
                "shutdown": 1,
            },
        )
