"""Check the CPU and CUDA drift protocols without starting a Rust worker."""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_drift as drift


class Protocol(unittest.TestCase):
    def test_power_modes_and_compaction_follow_the_control_options(self):
        for flags, modes, compact, unroll in [
            ("", ["power", "powi"], False, 1),
            (
                "--cuda --engine graph --inference graph --jax-static --jax-powi",
                ["powi"],
                True,
                1,
            ),
            ("--jax-static --no-jax-compact", ["power", "powi"], False, 1),
            ("--cuda --jax-unroll 0 --no-jax-powi", ["power"], False, 0),
            ("--jax-unroll 2 --jax-compact --jax-powi", ["powi"], True, 2),
        ]:
            args = drift.options(["bin", "--loss-only", "--steps", "3", *flags.split()])
            spec = drift.settings(args, args.task, args.method, args.seed)
            backend = "gpu" if args.cuda else "cpu"
            record = {
                "problem": {"spec": spec},
                "weights": [0.0],
                "backend": backend,
                "build": {},
                "model_transfer": False,
            }
            fit = drift.full_fit(record, [1], [0], [0, 1, 2])
            jax = SimpleNamespace(
                config=Mock(jax_disable_jit=False),
                default_backend=Mock(return_value=backend),
                __version__="stub",
            )
            with (
                self.subTest(flags=flags),
                patch.dict(sys.modules, {"jax": jax}),
                patch.object(drift, "configure", return_value={}),
                patch.object(drift, "profile_environment", return_value={}),
                patch.object(drift, "snapshots", return_value=(record, fit)) as rust,
                patch.object(drift, "peer", return_value=fit) as peer,
                patch.object(drift, "check_programs"),
            ):
                report = drift.run(args)
                self.assertEqual(report["power_modes"], modes)
                self.assertFalse(rust.call_args.kwargs["trace"])
                self.assertEqual(rust.call_args.kwargs["cuda"], args.cuda)
                for mode, call in zip(modes, peer.call_args_list, strict=True):
                    self.assertFalse(call.kwargs["trace"])
                    request = call.args[1]
                    self.assertEqual(request["jax_powi"], mode == "powi")
                    self.assertEqual(request["jax_static"], args.jax_static)
                    self.assertEqual(request["jax_unroll"], unroll)
                    self.assertEqual(request["jax_compact"], compact)
                    self.assertEqual(report[mode]["trace_status"], "not_requested")
                    self.assertNotIn("first_relu", report[mode])
                json.dumps(report, allow_nan=False)

    def test_invalid_modes_fail_before_launch(self):
        for flags in [
            "--jax-unroll 4",
            "--jax-unroll 0 --jax-static",
            "--engine graph",
            "--inference graph",
            "--workers 0",
            "--sync 0",
        ]:
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                drift.options(["bin", "--steps", "3", *flags.split()])

    def replay(self, *, gpu, mismatch=None, trace=True, backend=None):
        spec = {"steps": 3, "batch": 1, "sync": 2}
        order = []
        environment = {"CUBECL_ENVIRONMENT": "diagnostic"}

        def launch(argv, *, env):
            self.assertIs(env, environment)
            self.assertEqual(argv[-1], "--serve")
            count = json.loads(argv[1])["steps"]
            order.append(count)
            return contextlib.nullcontext(count)

        def header(n):
            return {
                "backend": backend or ("gpu" if gpu else "cpu"),
                "build": {"checked_gradients": True},
                "model_transfer": False,
                "weights": [0],
                "problem": {"spec": spec | {"steps": n}, "samples": list(range(n))},
            }

        def reply(n, request):
            if request == "verify":
                target = n - n % 2
                if mismatch == "target" and n == 3:
                    target = n
                return {"online": [n], "target": [target]}
            self.assertEqual(request, {"train": 1})
            costs = list(range(n))
            if mismatch == "loss" and n == 2:
                costs[1] += 1e-6
            return {"losses": costs}

        with (
            patch.object(drift, "process", launch),
            patch.object(drift, "read", header),
            patch.object(drift, "call", reply),
        ):
            _, fit = drift.snapshots(
                Path("q_control"), spec, cuda=gpu, environment=environment, trace=trace
            )
        return order, fit

    def test_both_devices_check_each_prefix_and_the_delayed_target(self):
        for gpu in (False, True):
            order, fit = self.replay(gpu=gpu)
            self.assertEqual(order, [3, 1, 2])
            np.testing.assert_array_equal(fit.path[:, 0], [0, 1, 2, 3])
            np.testing.assert_array_equal(fit.target, [2])
            order, fit = self.replay(gpu=gpu, trace=False)
            self.assertEqual(order, [3])
            self.assertIsNone(fit.path)
            with self.assertRaisesRegex(ValueError, "device"):
                self.replay(gpu=gpu, backend="cpu" if gpu else "gpu")

    def test_prefix_changes_invalidate_only_the_trace(self):
        for kind in ("loss", "target"):
            _, fit = self.replay(gpu=True, mismatch=kind)
            self.assertIsNone(fit.path)
            self.assertEqual(fit.issue["kind"], "prefix_" + kind)
            np.testing.assert_array_equal(fit.losses, [0, 1, 2])
            if kind == "loss":
                self.assertEqual(fit.issue["step"], 2)


class Diagnostics(unittest.TestCase):
    def test_rounding_and_out_of_tolerance_steps_are_separate(self):
        rust = np.array([1, 1.00001, 0.000006], dtype=np.float32)
        peer = np.array([1, 1, 0], dtype=np.float32)
        delta = drift.loss_difference(rust, peer)
        self.assertEqual(delta["first_loss_difference"]["step"], 2)
        self.assertEqual(delta["first_loss_outside_tolerance"]["step"], 3)
        self.assertGreater(delta["max_abs_loss"], 9e-6)
        self.assertIsNone(drift.loss_difference(peer, peer)["first_loss_difference"])

    def test_instrumentation_changes_cannot_supply_a_relu_witness(self):
        record = {"weights": [0], "problem": {"spec": {"steps": 3, "sync": 2}}}
        rust = drift.full_fit(record, [3], [2], [0, 1, 2])
        for models, costs, same_state, kind in [
            ([1, 2, 3], [0, 1, 2], True, "collector_mismatch"),
            ([1, 2, 3], [0, 1, 3], False, "collector_mismatch"),
            ([1, 2, 4], [0, 1, 3], True, "collector_online"),
            ([1, 1, 3], [0, 1, 3], True, "collector_target"),
        ]:
            ordinary = drift.full_fit(record, [3], [2], [0, 1, 3])
            other = drift.checked_path(
                ordinary, record, (np.array(models),), np.array(costs), same_state
            )
            report = drift.compare(record["problem"], rust, other)
            self.assertEqual(report["trace_status"], "unavailable")
            self.assertEqual(report["trace_issues"]["jax"]["kind"], kind)
            self.assertNotIn("first_relu", report)
            self.assertEqual(report["first_loss_difference"]["step"], 3)
            self.assertEqual(report["max_abs_loss"], 1.0)

    def test_cpu_oracle_observes_the_same_zero_loss_path_in_each_mode(self):
        try:
            import jax
        except ModuleNotFoundError as exc:
            if exc.name != "jax":
                raise
            self.skipTest("optional JAX benchmark is not installed")

        spec = {
            "steps": 3,
            "batch": 1,
            "hidden": 1,
            "sync": 2,
            "method": "double",
            "rate": 0.004,
            "boundary": "fit",
        }
        problem = {
            "spec": spec,
            "features": [[1.0], [0.0]],
            "live": [0],
            "legal": [[0], []],
            "samples": [
                {
                    "state": 0,
                    "action": 0,
                    "next": i,
                    "discount": 0 if i else 0.9,
                    "reward": 0,
                }
                for i in (0, 1, 0)
            ],
        }
        record = {
            "weights": [0.0] * 4,
            "problem": problem,
            "build": {"checked_gradients": True},
        }
        with jax.default_device(jax.devices("cpu")[0]):
            for flags, transfer in [
                ("--no-jax-powi", False),
                ("--jax-unroll 2 --jax-compact --jax-powi", False),
                ("--jax-unroll 0 --jax-powi", True),
                ("--jax-static --jax-powi", False),
                ("--jax-static --no-jax-compact --no-jax-powi", True),
            ]:
                args = drift.options(["bin", "--steps", "3", *flags.split()])
                with self.subTest(flags=flags):
                    fit = drift.peer(
                        record | {"model_transfer": transfer}, drift.jax_options(args)
                    )
                    self.assertIsNone(fit.issue)
                    np.testing.assert_array_equal(fit.path, np.zeros((4, 4)))
                    report = drift.compare(problem, fit, fit)
                    self.assertEqual(
                        report["trace_status"], "matched_losses_and_endpoints"
                    )
                    self.assertIsNone(report["first_relu"])


class Divergence(unittest.TestCase):
    problem: ClassVar = {
        "spec": {"steps": 2, "batch": 1, "hidden": 1},
        "samples": [{"state": 0}, {"state": 1}],
        "features": [[0.0], [1.0]],
    }

    def test_prefix_preserves_every_other_field(self):
        full = self.problem
        first = full | {
            "spec": full["spec"] | {"steps": 1},
            "samples": full["samples"][:1],
        }
        drift.verify_prefix(full, first, 1)
        for bad in (
            full,
            first | {"features": []},
            first | {"samples": [{"state": 1}]},
        ):
            with self.assertRaisesRegex(ValueError, "prefixes"):
                drift.verify_prefix(full, bad, 1)
        with self.assertRaisesRegex(ValueError, "length"):
            drift.verify_prefix(full, full, 3)

    def test_sign_is_measured_on_the_incoming_model_before_the_update(self):
        rust = np.array([[1.0, -1.0], [1.0, -1.0], [1.0, -1.0]])
        other = rust.copy()
        losses = (np.zeros(2), np.zeros(2))
        self.assertIsNone(
            drift.divergence(self.problem, (rust, other), losses)["first_relu"]
        )
        other[1, 1] += 0.125
        other[2, 1] -= 0.5
        witness = drift.divergence(self.problem, (rust, other), losses)
        self.assertEqual(witness["steps_with_relu_difference"], 1)
        self.assertEqual(
            witness["first_relu"],
            {
                "step": 2,
                "state": 1,
                "unit": 0,
                "rust": 0.0,
                "jax": 0.125,
                "weight_gap_before": 0.125,
                "weight_gap_after": 0.5,
            },
        )
        for invalid in (other[:-1], other + 1, np.full_like(other, np.nan)):
            with self.assertRaises(ValueError):
                drift.divergence(self.problem, (rust, invalid), losses)
