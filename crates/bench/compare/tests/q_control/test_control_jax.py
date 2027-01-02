"""Optional JAX control worker checks."""

import contextlib
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_config
import control_drift
import control_options
import control_profile


class JitConfiguration(unittest.TestCase):
    @patch.dict(os.environ, JAX_DISABLE_JIT="0")
    def test_continuous_groups_are_explicit_and_preserve_the_workload(self):
        common = ["bin", "--steps", "6", "--group-steps"]
        args = control_options.options([*common, "2"])
        spec = control_config.settings(args, "lake", "double", 41)
        self.assertEqual(control_config.boundary_label(spec), "group(2)")
        self.assertNotIn("group_steps", control_config.workload_spec(spec))
        for boundary in (["--group-steps", "2"], ["--boundary", "step"]):
            request = ["bin", "--engine", "schedule", *boundary]
            control_options.options(request)
            control_options.options(
                [*request, "--reference", "other", "--reference-engine", "burn"]
            )
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                control_options.options([*request, "--cuda"])
        for extra in (
            ["0"],
            ["4"],
            ["2", "--boundary", "step"],
            ["2", "--jax-static"],
            ["2", "--jax-unroll", "3"],
        ):
            with (
                self.subTest(extra=extra),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                control_options.options([*common, *extra])
        spec.update(sync=2, batch=1)
        data = {
            "spec": spec,
            "samples": [{"discount": 0.9}] * 6,
            "live": [0],
            "legal": [[0]],
        }
        header = {"problem": data, "host_head": [1, 1], "model_transfer": False}
        trace = {"transfers": {"dtoh": {"bytes": 24, "calls": 2}}}
        with self.assertRaisesRegex(ValueError, "at least 3"):
            control_profile.payload(trace, header, "train", 1)
        build = {"reuse_synced_scores": True}
        self.assertEqual(control_profile.passes(data, "train", build), (18, 6))
        spec["group_steps"] = 3
        control_profile.payload(trace, header, "train", 1)
        self.assertEqual(control_profile.passes(data, "train", build), (16, 6))

    @patch.dict(os.environ, JAX_DISABLE_JIT="0")
    def test_sync_uses_rust_period_and_only_jax_needs_an_int32_counter(self):
        args = ["bin", "--sync", str(2**64 - 1)]
        self.assertEqual(control_options.options(args).sync, 2**64 - 1)
        long_fit = [*args, "--steps", str(2**31)]
        control_options.options([*long_fit, "--reference", "other"])
        for request, message in (
            (long_fit, "JAX steps must fit in int32"),
            (["bin", "--sync", str(2**64)], "sync outside u64"),
        ):
            with (
                self.subTest(request=request),
                contextlib.redirect_stderr(io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                control_options.options(request)
            self.assertIn(message, error.getvalue())

    def test_disabled_jit_rejects_only_jax_comparisons_before_launch(self):
        profile = ["--program", "bin", "--output", "trace"]
        with patch.dict(os.environ, JAX_DISABLE_JIT="1"):
            for parser, args in (
                (control_options, ["bin", "--gate"]),
                (control_profile, [*profile, "--jax"]),
                (control_drift, ["bin"]),
            ):
                with (
                    self.subTest(parser=parser.__name__),
                    contextlib.redirect_stderr(io.StringIO()) as error,
                    self.assertRaises(SystemExit),
                ):
                    parser.options(args)
                self.assertIn("JAX_DISABLE_JIT", error.getvalue())
            control_options.options(["bin", "--reference", "other", "--gate"])
            control_profile.options(profile)
            self.assertEqual(os.environ["JAX_DISABLE_JIT"], "1")

    def test_worker_checks_effective_flag_before_applying_options(self):
        jax = Mock()
        jax.config.jax_disable_jit = True
        with self.assertRaisesRegex(ValueError, "JAX_DISABLE_JIT"):
            control_config.configure_jax(jax)
        jax.config.update.assert_not_called()
        jax.config.jax_disable_jit = False
        control_config.configure_jax(jax, cpu_async=False)
        self.assertEqual(
            jax.config.update.call_args_list,
            [
                call("jax_cpu_enable_async_dispatch", False),
                call("jax_default_matmul_precision", "highest"),
            ],
        )

    def test_worker_drops_final_outputs_before_reply(self):
        from array import array
        from weakref import ref

        refs = []

        def output(*_):
            x = array("f")
            refs.append(ref(x))
            return x

        def fit():
            self.assertTrue(all(r() is None for r in refs))
            return (output(),), output()

        def emit(message):
            if "times_ns" in message:
                self.assertTrue(all(r() is None for r in refs))

        jax = Mock(__version__="test")
        jax.config.jax_disable_jit = False
        numpy = Mock(asarray=lambda x: x, ndarray=tuple)
        modules = {"jax": jax, "jax.numpy": jax.numpy, "numpy": numpy}
        with (
            patch.dict(sys.modules, modules),
            patch("builtins.input", return_value='{"problem":{"spec":{}}}'),
            patch.object(sys, "stdin", io.StringIO('{"train":3}\n{"infer":1}\n')),
        ):
            sys.modules.pop("control_jax", None)
            import control_jax as worker

            worker.prepare = lambda _: (((), (), None, None), [])
            worker.trainer = Mock()
            worker.fit_function = lambda *_: fit
            worker.infer = output
            worker.emit = emit
            worker.main()
        self.assertEqual(len(refs), 8)


class OptionalOracle(unittest.TestCase):
    def test_adam_guard_is_paired_and_detects_a_finite_huber_overflow(self):
        try:
            import control_jax as oracle
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name != "jax":
                raise
            self.skipTest("optional JAX benchmark is not installed")

        spec = {"steps": 1, "sync": 2, "method": "returns", "rate": 0.01}
        weights = oracle.unpack(
            np.asarray([1.0, 0.0, 1.0, 0.0], dtype=np.float32), 1, 1, 1
        )
        actions = np.array([[0]], dtype=np.int32)
        target = np.array([[0.0]], dtype=np.float32)
        for checked in (False, True):
            train = oracle.trainer(spec, checked=checked)
            for x in [1.0, 1e20]:
                states = np.array([[[x]]], dtype=np.float32)
                _, losses = train(weights, (states, actions, target))
                self.assertEqual(np.isfinite(losses[0]), not (checked and x > 1e19))

    def test_bootstrap_checks_all_and_only_legal_scores_on_live_edges(self):
        try:
            import control_jax as oracle
            import jax
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name != "jax":
                raise
            self.skipTest("optional JAX benchmark is not installed")

        def constant(values):
            # Constant output biases allow an invalid unselected prediction
            # without affecting any other score.
            return oracle.unpack(
                np.array([0, 0, 0, 0, 0, *values], np.float32), 1, 1, 3
            )

        child = np.ones((2, 1), np.float32)
        order = np.array([[2, 1, -1], [2, 1, -1]], np.int32)
        rewards = np.array([1.0, 2.0], np.float32)
        discounts = np.array([0.5, 0.0], np.float32)
        call = jax.jit(oracle.bootstrap, static_argnums=(0,))

        def evaluate(method, online, target):
            return np.asarray(
                call(
                    method,
                    constant(online),
                    constant(target),
                    child,
                    order,
                    rewards,
                    discounts,
                )
            )

        policy = [np.nan, 5, 5]
        critic = [np.inf, 4, 2]
        # First legal argmax wins ties. A masked nonfinite score is irrelevant.
        np.testing.assert_array_equal(evaluate("double", policy, critic), [2, 2])
        np.testing.assert_array_equal(evaluate("dqn", policy, critic), [3, 2])
        for x in (np.nan, -np.inf, np.inf):
            broken = [0, x, 1]
            for method, selector, payoff in (
                ("double", policy, broken),
                ("double", broken, critic),
                ("dqn", policy, broken),
            ):
                live, closed = evaluate(method, selector, payoff)
                self.assertTrue(np.isnan(live))
                self.assertEqual(closed, 2.0)

        order.fill(-1)
        rewards[1] = -0.0
        for method in ("double", "dqn"):
            live, closed = evaluate(method, [0, 0, 0], [1, 2, 3])
            self.assertTrue(np.isnan(live))
            self.assertEqual(closed, 0.0)
            self.assertTrue(np.signbit(closed))

    def test_transferred_models_match_resident_scan_and_each_step(self):
        try:
            import control_jax as oracle
            import jax
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name != "jax":
                raise
            self.skipTest("optional JAX benchmark is not installed")

        spec = {
            "steps": 3,
            "rate": 0.01,
            "batch": 2,
            "hidden": 5,
            "method": "double",
            "inference": "resident",
        }
        problem = {
            "features": [[0.2, 0.7], [0.1, -0.25], [-0.3, 0.1]],
            "legal": [[2, 1], [1, 0], []],
            "live": [0, 1],
            "samples": [
                {
                    "state": i % 2,
                    "action": 1,
                    "next": (i + 1) % 3,
                    "reward": -i / 4,
                    "discount": 0.0 if (i + 1) % 3 == 2 else 0.9,
                }
                for i in range(6)
            ],
        }
        initial = np.linspace(-0.3, 0.4, 33, dtype=np.float32)

        def fit(
            transfer,
            boundary,
            unroll,
            *,
            compact=False,
            static=False,
            powi=False,
            sync=2,
        ):
            request = spec | {"boundary": boundary, "sync": sync}
            record = {
                "problem": problem | {"spec": request},
                "model_transfer": transfer,
                "jax_compact": compact,
                "jax_static": static,
                "jax_unroll": unroll,
                "jax_powi": powi,
                "weights": initial.tolist(),
            }
            (w, batches, _, host), _ = oracle.prepare(record)
            if transfer:
                self.assertEqual(host.shape, initial.shape)
            if static or boundary == "step":
                rows = [(b[0] if powi else b)[2].shape[0] for b in batches]
            else:
                children = (batches[0] if powi else batches)[2]
                rows = [children.shape[1]] * children.shape[0]
            estimated = control_profile.jax_successor_rows(record)
            self.assertEqual(rows, estimated["input_by_step"])
            run = oracle.fit_function(
                oracle.trainer(request, unroll=unroll, static=static, powi=powi),
                w,
                batches,
                host,
            )
            state, losses = run()
            if transfer:
                self.assertEqual(len(state), 2)
                for model in state:
                    self.assertIsInstance(model, np.ndarray)
                    self.assertEqual(model.shape, initial.shape)
                return *state, losses
            return *[
                np.concatenate([p.ravel() for p in model])
                for model in jax.device_get(state[:2])
            ], losses

        schedule = oracle.adam_schedule(2048)
        self.assertEqual(schedule.dtype, np.float32)
        self.assertEqual(schedule.shape, (2048, 2))
        for n in [1, 2, 3, 8, 31, 108, 512, 2048]:

            def power(x, i):
                v = np.float32(1)
                x = np.float32(x)
                while i:
                    if i & 1:
                        v *= x
                    i >>= 1
                    if i:
                        x *= x
                return v

            root = np.sqrt(np.float32(1) - power(0.999, n))
            scale = root / (np.float32(1) - power(0.9, n))
            np.testing.assert_array_equal(schedule[n - 1], [root, scale])

        expected = fit(False, "step", 1)
        matched = fit(False, "step", 1, powi=True)
        for static in (False, True):
            observed = fit(True, "fit", 1, compact=True, static=static, powi=True)
            for x, y in zip(matched, observed, strict=True):
                np.testing.assert_allclose(x, y, atol=2e-6, rtol=2e-5)
        self.assertFalse(np.array_equal(expected[0], expected[1]))
        self.assertFalse(np.array_equal(expected[1], initial))
        for boundary in ("fit", "step"):
            with self.subTest(boundary=boundary):
                online, target, _ = fit(False, boundary, 1, sync=2**64 - 1)
                np.testing.assert_array_equal(target, initial)
                self.assertFalse(np.array_equal(online, initial))
        online, target, _ = fit(False, "fit", 1, sync=spec["steps"])
        np.testing.assert_array_equal(target, online)
        for transfer, unroll in [(False, 1), (True, 1), (True, 2), (True, 0)]:
            with self.subTest(transfer=transfer, unroll=unroll):
                observed = fit(transfer, "fit", unroll)
                for x, y in zip(expected, observed, strict=True):
                    np.testing.assert_allclose(x, y, atol=2e-6, rtol=2e-5)

        for pattern in [(0, 0, 0, 0, 0, 0), (1, 0, 0, 1, 0, 0)]:
            for i, (sample, flag) in enumerate(
                zip(problem["samples"], pattern, strict=True)
            ):
                sample["next"] = i % 2 if flag else 2
                sample["discount"] = flag * 0.9
            expected = fit(False, "step", 1)
            for transfer in (False, True):
                with self.subTest(live=pattern, transfer=transfer, static=True):
                    observed = fit(transfer, "fit", 1, compact=True, static=True)
                    for x, y in zip(expected, observed, strict=True):
                        np.testing.assert_allclose(x, y, atol=2e-6, rtol=2e-5)
            for transfer, boundary in [(False, "step"), (True, "fit"), (False, "fit")]:
                with self.subTest(live=pattern, transfer=transfer, boundary=boundary):
                    observed = fit(transfer, boundary, 1, compact=True)
                    for x, y in zip(expected, observed, strict=True):
                        np.testing.assert_allclose(x, y, atol=2e-6, rtol=2e-5)
