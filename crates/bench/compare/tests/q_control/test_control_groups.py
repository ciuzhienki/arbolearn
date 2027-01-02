"""Matched grouped fits, including reusable recordings and diagnostics."""

import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_config as config
import control_options
import control_profile_checks as checks
import control_profile_trace as trace


class ResidentGroups(unittest.TestCase):
    def test_program_comparison_preserves_execution_settings(self):
        import control_gaps

        report = {
            "workers": 2,
            "affinity": [0, 1],
            "build": {"fusion": False},
            "machine": "x86_64",
            "workload_sha256": "7" * 64,
            "replay_sha256": "b" * 64,
            "program_sha256": "0" * 64,
            "backend": "rust",
            "operation": "train",
            "warmup": 4,
            "repeat": 3,
            "scope": "warm",
            "spec": {"engine": "rolling", "group_steps": 2},
        }
        other = dict(report, program_sha256="1" * 64)
        key = control_gaps.identity
        self.assertNotEqual(key(report, False), key(other, False))
        self.assertEqual(key(report, True), key(other, True))
        for change in (
            {"spec": dict(report["spec"], group_steps=4)},
            {"build": {"fusion": True}},
            {"scope": "first"},
            {"repeat": 2},
            {"replay_sha256": "f" * 64},
            {"graphs": {}},
            {"affinity": [1, 2]},
            {"machine": "aarch64"},
        ):
            self.assertNotEqual(key(report, True), key(other | change, True))
        for change in (
            {"program_sha256": ""},
            {"backend": "jax"},
            {"replay_sha256": "?" * 64},
        ):
            with self.assertRaises(ValueError):
                key(other | change, True)

    def test_continuous_groups_keep_moments_targets_and_device_inputs(self):
        try:
            import control_jax as oracle
            import jax
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name != "jax":
                raise
            self.skipTest("optional JAX benchmark is not installed")

        spec = {
            "steps": 6,
            "sync": 4,
            "batch": 2,
            "hidden": 3,
            "rate": 0.01,
            "method": "double",
        }
        problem = {
            "features": [[1.0], [-0.5]],
            "legal": [[0, 1], [1]],
            "live": [0, 1],
            "samples": [
                {
                    "state": i % 2,
                    "action": 1,
                    "next": i % 2,
                    "reward": i / 12,
                    "discount": 0.9 if i % 4 else 0.0,
                }
                for i in range(12)
            ],
        }

        def run(settings, powi, *, controls=False):
            record = {
                "problem": problem | {"spec": settings},
                "weights": np.linspace(-0.2, 0.4, 14).tolist(),
                "backend": "gpu",
                "model_transfer": False,
                "jax_powi": powi,
                "jax_controls": controls,
            }
            (w, batches, evaluation, host), _ = oracle.prepare(record)
            self.assertIsNone(host)
            self.assertTrue(
                all(isinstance(x, jax.Array) for x in jax.tree.leaves(batches))
            )
            # Inspect the real input buffers before every donated call.
            # Only the test reads addresses. The worker is single-device.
            fixed = jax.tree.leaves((w, batches, evaluation))
            frozen = [np.array(x, copy=True) for x in fixed]
            protected = {x.unsafe_buffer_pointer() for x in fixed}
            donated = []
            jit = jax.jit

            def watch(*args, **kwargs):
                compiled = jit(*args, **kwargs)
                if not kwargs.get("donate_argnums"):
                    return compiled
                self.assertEqual(kwargs["donate_argnums"], (0,))

                def consume(state, rows):
                    leaves = jax.tree.leaves(state)
                    addresses = {x.unsafe_buffer_pointer() for x in leaves}
                    self.assertEqual(len(addresses), len(leaves))
                    self.assertTrue(protected.isdisjoint(addresses))
                    # Inspect the step only on the synchronous path.
                    donated.append(
                        None if settings.get("defer_losses") else int(state[-1])
                    )
                    return compiled(state, rows)

                return consume

            with patch.object(jax, "jit", watch):
                train = oracle.trainer(
                    settings, checked=True, powi=powi, controls=controls
                )
            expected = []
            if width := settings.get("group_steps"):
                self.assertEqual(len(batches), spec["steps"] // width)
                self.assertTrue(
                    all(x.shape[0] == width for x in jax.tree.leaves(batches))
                )
                initial_result, groups = train(w, batches)
                protected.update(
                    x.unsafe_buffer_pointer() for x in jax.tree.leaves(initial_result)
                )
                if width == settings["steps"]:
                    self.assertIsInstance(groups, jax.Array)
                    groups = [np.asarray(groups)]
                elif 1 < settings["sync"] <= settings["steps"]:
                    expected = list(range(0, settings["steps"], width)) * 2
                    if settings.get("defer_losses"):
                        expected = [None] * len(expected)
                self.assertIsInstance(groups, list)
                self.assertTrue(
                    all(
                        isinstance(v, np.ndarray) and v.shape == (width,)
                        for v in groups
                    )
                )
            state, losses = oracle.fit_function(train, w, batches, host)()
            self.assertEqual(donated, expected)
            for actual, original in zip(fixed, frozen, strict=True):
                np.testing.assert_array_equal(actual, original)
            if width:
                np.testing.assert_array_equal(losses, np.concatenate(groups))
                for x, y in zip(
                    jax.tree.leaves(initial_result), jax.tree.leaves(state), strict=True
                ):
                    np.testing.assert_array_equal(x, y)
            self.assertEqual(losses.shape, (6,))
            self.assertEqual(int(state[-1]), 6)
            self.assertEqual(
                np.array_equal(state[0][-1], state[1][-1]),
                settings["steps"] % settings["sync"] == 0,
            )
            return jax.tree.leaves((state, losses))

        for powi in (False, True):
            full = run(spec, powi)
            for width in (1, 2, 3, 6):
                with self.subTest(width=width, powi=powi):
                    grouped = run(spec | {"group_steps": width}, powi)
                    for x, y in zip(full, grouped, strict=True):
                        np.testing.assert_allclose(x, y, rtol=2e-5, atol=2e-6)

        for width, sync in ((1, 1), (2, 2**64 - 1), (2, 4), (3, 4), (6, 5)):
            with self.subTest(width=width, sync=sync):
                case = spec | {"group_steps": width, "sync": sync}
                if sync in (1, 2**64 - 1):
                    run(case, False)
                native = run(case, True)
                controlled = run(case, True, controls=True)
                for x, y in zip(native, controlled, strict=True):
                    np.testing.assert_allclose(x, y, rtol=2e-5, atol=2e-6)
                deferred = run(
                    case
                    | {"engine": "rolling", "boundary": "fit", "defer_losses": True},
                    True,
                    controls=True,
                )
                for x, y in zip(controlled, deferred, strict=True):
                    np.testing.assert_array_equal(x, y)

    @patch.dict(os.environ, JAX_DISABLE_JIT="0")
    def test_failed_update_of_an_unselected_bias_still_invalidates_the_fit(self):
        try:
            import control_jax as oracle
        except ModuleNotFoundError as exc:
            if exc.name != "jax":
                raise
            self.skipTest("optional JAX benchmark is not installed")

        spec = {
            "steps": 2,
            "sync": 2,
            "batch": 1,
            "hidden": 1,
            "rate": 3.0 * 2**126,
            "method": "returns",
            "group_steps": 1,
        }
        problem = {
            "features": [[0.0]],
            "legal": [[0, 1]],
            "live": [0],
            "spec": spec,
            "samples": [{"state": 0, "action": a, "target": 1.0} for a in (0, 1)],
        }
        for controls in (False, True):
            record = {
                "problem": problem,
                "weights": [0.0] * 6,
                "jax_powi": True,
                "jax_controls": controls,
            }
            (w, batches, _, _), _ = oracle.prepare(record)
            train = oracle.trainer(spec, checked=True, powi=True, controls=controls)
            # Both selected predictions are finite. At the second step,
            # Adam's first moment still changes the bias for action zero.
            with (
                self.subTest(controls=controls),
                self.assertRaisesRegex(ValueError, "non-finite training loss"),
            ):
                train(w, batches)

    def test_rolling_requires_an_explicit_cuda_group_and_confirmed_controls(self):
        base = ["x", "--steps", "6"]
        valid = "--cuda --engine rolling --group-steps 2 --jax-controls --jax-powi"
        args = control_options.options(base + valid.split())
        self.assertTrue(config.jax_options(args)["jax_controls"])
        config.check_cpu_dispatch(args, {"jax_controls": True})
        for missing in ({}, {"jax_controls": False}, {"jax_controls": 1}):
            with self.assertRaisesRegex(ValueError, "controls"):
                config.check_cpu_dispatch(args, missing)
        for flags in [
            "--cuda --engine rolling",
            "--engine rolling --group-steps 2",
            "--cuda --engine graph --group-steps 2",
            "--cuda --engine rolling --group-steps 4",
            valid + " --boundary step",
            valid + " --jax-static",
            valid + " --reference x",
            "--jax-controls --jax-powi",
            "--group-steps 2 --jax-controls",
        ]:
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                control_options.options(base + flags.split())

    def test_controls_follow_the_global_step_and_require_real_corrections(self):
        import numpy as np

        spec = {"steps": 6, "rate": 0.25, "sync": 4}
        schedule = np.arange(1, 13, dtype=np.float32).reshape(6, 2)
        table = config.group_controls(spec, schedule)
        self.assertEqual(table.dtype, np.float32)
        np.testing.assert_array_equal(table[:, 0], 0.25)
        np.testing.assert_array_equal(table[:, 1], schedule[:, 1])
        np.testing.assert_array_equal(table[:, 2], np.float32(1e-5) * schedule[:, 0])
        np.testing.assert_array_equal(table[:, 3], [0, 0, 0, 1, 0, 0])
        for bad in (schedule[:5], schedule.astype(float), -schedule, schedule * np.nan):
            with self.assertRaises(ValueError):
                config.group_controls(spec, bad)
        for change in ({"rate": float("inf")}, {"sync": 0}, {"sync": 2**64}):
            with self.assertRaises(ValueError):
                config.group_controls(spec | change, schedule)


class RollingTraces(unittest.TestCase):
    def header(self, method="double", live=True):
        spec = {
            "engine": "rolling",
            "method": method,
            "steps": 6,
            "batch": 1,
            "group_steps": 2,
            "sync": 4,
            "boundary": "fit",
        }
        samples = [{"discount": int(live and i == 3)} for i in range(6)]
        return {
            "problem": {"spec": spec, "samples": samples},
            "build": dict.fromkeys(
                (
                    "cube_adam",
                    "grouped_adam",
                    "split_adam_kernels",
                    "cube_root",
                    "row_losses",
                    "eager_cuda",
                    "profile_rolling",
                    "reuse_synced_scores",
                ),
                True,
            ),
        }

    def test_dense_group_counts_include_closed_batches_and_one_initial_target_reset(
        self,
    ):
        for method, live, forwards in [
            ("double", True, 18),
            ("dqn", True, 12),
            ("double", False, 6),
            ("returns", False, 6),
        ]:
            header = self.header(method, live)
            data = header["problem"]
            self.assertEqual(
                checks.passes(data, "train", header["build"]), (forwards, 6)
            )
            groups, refresh = checks.rolling_groups(data)
            self.assertEqual((groups, refresh), (3, 9 if live else 7))
            result = {"graphs": {"calls": 6}, "external": {"calls": 2 * refresh}}
            checks.check_graphs(result, header, 2, "train")
            for key in result:
                with self.assertRaises(ValueError):
                    checks.check_graphs(
                        result | {key: {"calls": 1}}, header, 2, "train"
                    )
            calls = {
                "selected_huber_A": 6,
                "step_kernel_group_B": 6,
                "refresh_kernel_P": refresh,
                "first_kernel_A": 6 if live else 0,
            }
            kernels = {k: {"calls": 2 * count} for k, count in calls.items()}
            report = {"kernel_breakdown": kernels}
            checks.check_dispatch(report, header, 2)
            kernels["step_kernel_group_B"]["calls"] -= 1
            kernels["step_kernel_C"] = {"calls": 1}
            with self.assertRaisesRegex(ValueError, "step_kernel_group"):
                checks.check_dispatch(report, header, 2)

    def test_whole_graph_accepts_proven_external_refreshes_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.sqlite"
            with contextlib.closing(sqlite3.connect(path)) as db:
                db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES(1,'cuGraphLaunch'), (2,'refresh_kernel_A'), (3,'gemm');
                CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER(start,end,nameId);
                INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES(1,2,1);
                CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start,end);
                INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(12,33);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName,graphNodeId);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(4,7,2,0);
                """)
                result = trace.summarize_trace(path, whole_graph=True)
                self.assertEqual(result["external"]["calls"], 1)
                self.assertEqual(result["gpu_span_ms"], 29 / 1e6)
                self.assertNotIn("gpu_busy_ms", result)
                import control_gaps

                report = dict(
                    result,
                    scope="warm",
                    operation="train",
                    transfers={"dtoh": {"calls": 1, "bytes": 4, "ns": 2}},
                )
                (summary,) = control_gaps.observations(report, None)
                self.assertEqual(summary["trace"], "graph")
                self.assertEqual(summary["graph_intervals"], 1)
                self.assertEqual(summary["graph_interval_ms"], 21 / 1e6)
                self.assertEqual(summary["refresh_kernels"], 1)
                self.assertEqual(summary["launch_calls"], 1)
                self.assertEqual(summary["event_queries"], 0)
                queried = report | {
                    "api": report["api"] | {"cuEventQuery": {"calls": 64}}
                }
                (summary,) = control_gaps.observations(queried, None)
                self.assertEqual(summary["event_queries"], 64)
                self.assertNotIn("busy_ms", summary)
                self.assertNotIn("idle_ms", summary)
                self.assertNotIn("kernels", summary)
                for change in ({"kernels": {}}, {"gpu_busy_ms": 0}, {"gpu_span_ms": 0}):
                    with self.assertRaises(ValueError):
                        list(control_gaps.observations(report | change, None))
                for node, kind in ((1, 2), (None, 2), (0, 3)):
                    db.execute(
                        "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=?,shortName=?",
                        (node, kind),
                    )
                    db.commit()
                    with self.assertRaises(ValueError):
                        trace.summarize_trace(path, whole_graph=True)
                db.executescript("""
                ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN correlationId;
                UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=NULL, shortName=2, correlationId=41;
                INSERT INTO StringIds VALUES(4,'cuLaunchKernel');
                ALTER TABLE CUPTI_ACTIVITY_KIND_DRIVER ADD COLUMN correlationId;
                UPDATE CUPTI_ACTIVITY_KIND_DRIVER SET correlationId=41;
                """)
                # A graph submission with the same ID does not prove a
                # separate input refresh. A direct submission does.
                with self.assertRaisesRegex(ValueError, "direct launch"):
                    trace.summarize_trace(path, whole_graph=True)
                db.executescript("UPDATE CUPTI_ACTIVITY_KIND_DRIVER SET nameId=4")
                verified = trace.summarize_trace(path, whole_graph=True)
                self.assertEqual(verified["external"], result["external"])
                for start, end in ((10, 13), (33, 35)):
                    db.execute(
                        "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=?,end=?",
                        (start, end),
                    )
                    db.commit()
                    with self.assertRaisesRegex(ValueError, "separate graph"):
                        trace.summarize_trace(path, whole_graph=True)
                db.executescript("""
                DROP TABLE CUPTI_ACTIVITY_KIND_KERNEL;
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(4,7,2);
                """)
                with self.assertRaises(ValueError):
                    trace.summarize_trace(path, whole_graph=True)
