"""The same frozen network runs on fixed, callback, and materialized rules."""

import contextlib
import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import take_away

TEST_CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"

WEIGHTS = {
    "inputs": 2,
    "hidden": 2,
    "outputs": 4,
    "data": [
        1.0,
        -1.0,
        -1.0,
        0.5,
        0.0,
        0.25,
        0.25,
        1.0,
        -0.5,
        0.5,
        -0.25,
        1.0,
        0.5,
        -0.5,
        0.0,
        0.0,
        1.0,
        -1.0,
    ],
}


def run_cli(*options):
    """Run a small search and return the printed report."""
    argv = ["take_away.py", "--batch", "1", "--budget", "2", "--repeat", "1", *options]
    output = io.StringIO()
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(output):
        take_away.main()
    return output.getvalue()


def to_single(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def check_column(expected, actual, tolerance, name):
    if isinstance(expected, list):
        for i, (x, y) in enumerate(zip(expected, actual, strict=True)):
            check_column(x, y, tolerance, f"{name}[{i}]")
    elif (
        not math.isfinite(expected)
        or not math.isfinite(actual)
        or abs(expected - actual) > tolerance
    ):
        raise AssertionError(f"{name} expected {expected}, got {actual}")


def compare_weights(weights, cuda=None):
    from arbolearn_native import Table

    starts = [(8, 0), (15, 1), (2, 0), (1, 1), (1, 0), (0, 1), (8, 0)]
    slots = list(range(len(starts)))
    fixed = Table(
        take_away.states(),
        features=take_away.features(),
        weights=weights,
        cuda=cuda,
    )
    callback = take_away.callback_model(iter(starts), weights=weights, workers=2)
    uncached = take_away.callback_model(starts, weights=weights, cache=False)
    dense = callback.materialize(max_states=48, cuda=cuda)
    pairs = [
        (
            fixed.to_f32(compensated=on),
            dense.to_f32(compensated=on),
            callback.materialize_f32(max_states=48, cuda=cuda, compensated=on),
        )
        for on in (False, True)
    ]
    for budget in [0, 1, 28, 128]:
        opts = {
            "budget": budget,
            "row_budgets": [0, 8, 7, 13, 5, 1, 128],
            "row_seeds": range(len(slots)),
            "gumbel_scale": 0.5,
            "search_single_action": True,
        }
        roots = [2 * n + p for n, p in starts]
        for single, materialized, direct in pairs:
            result = materialized.search(slots, **opts)
            if (
                single.search(roots, **opts) != result
                or direct.search(slots, **opts) != result
            ):
                raise AssertionError(f"f32 tables differ at budget {budget}")
        expected = fixed.search(roots, **opts)
        for model in [callback, uncached, dense]:
            result = model.search(slots, **opts)
            # CPU callbacks and CUDA can round the same weighted sum one unit in the last place apart.
            # Keep same-backend checks and all discrete columns exact.
            device_changed = cuda is not None and model is not dense
            for name, column in expected._asdict().items():
                floating = name not in {"action", "visits"}
                tolerance = 2e-12 if device_changed and floating else 0.0
                check_column(
                    column,
                    getattr(result, name),
                    tolerance,
                    f"{type(model).__name__} budget {budget} {name}",
                )


@unittest.skipUnless(
    find_spec("arbolearn_native"), "requires the optional Python bindings"
)
class BurnCallbacks(unittest.TestCase):
    def test_identical_network_on_all_native_paths(self):
        cuda = 0 if TEST_CUDA else None
        compare_weights(WEIGHTS, cuda)

    def test_f32_narrows_frozen_f64_predictions(self):
        from arbolearn_native import Table

        # These weights make the f64 outputs inexact in f32.
        weights = {**WEIGHTS, "data": [0.7 * x for x in WEIGHTS["data"]]}
        cuda = 0 if TEST_CUDA else None
        table = Table(
            take_away.states(),
            features=take_away.features(),
            weights=weights,
            cuda=cuda,
        )
        roots = list(range(2, 32))
        double = table.search(roots, budget=0).value
        rounded = [[to_single(x) for x in row] for row in double]
        self.assertNotEqual(rounded, double)
        for on in (False, True):
            single = table.to_f32(compensated=on)
            self.assertEqual(single.search(roots, budget=0).value, rounded)

    def test_compensated_backups_keep_the_equal_means_at_nine_stones(self):
        from arbolearn_native import Table

        cuda = 0 if TEST_CUDA else None
        table = Table(take_away.states(), cuda=cuda)
        narrow = table.to_f32(compensated=True)
        roots = [18, 18]
        options = {"budget": 63, "row_budgets": [62, 63]}
        expected = table.search(roots, **options)
        got = narrow.search(roots, **options)
        self.assertEqual(got.visits, [[31, 31], [32, 31]])
        self.assertEqual(got.visits, expected.visits)
        self.assertEqual(got.action, expected.action)
        q = to_single(1.0 / 31)
        self.assertEqual(got.qvalues[0], [[q, -q], [q, -q]])
        if cuda is not None:
            options["cuda_batch_limit"] = 1
        self.assertEqual(narrow.search(roots, actions_only=True, **options), got.action)

    def test_cli_with_weights(self):
        gpu = TEST_CUDA
        device = "gpu" if gpu else "cpu"
        name = "CUDA" if gpu else "CPU"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.json"
            path.write_text(json.dumps(WEIGHTS))
            for backend in ("auto", "native", "materialized"):
                for extra in ([], ["--compensated"]):
                    with self.subTest(backend=backend, extra=extra):
                        report = run_cli(
                            *("--backend", backend, "--device", device),
                            *("--precision", "f32", "--weights", str(path), *extra),
                        )
                        kind = "f32 compensated" if extra else "f32"
                        self.assertTrue(report.startswith(f"Rust {name} {kind}"))


class Options(unittest.TestCase):
    """Check option handling with a stand-in for the optional extension."""

    def setUp(self):
        self.native = mock.Mock()
        self.native.cuda_count.return_value = 0
        self.table = self.native.Table.return_value
        self.native.Recurrent.return_value.materialize.return_value = self.table
        result = SimpleNamespace(action=[1], visits=[[1, 1]])
        self.table.search.return_value = result
        self.table.to_f32.return_value.search.return_value = result
        self.native.F32Table.return_value.search.return_value = result
        self.native.Recurrent.return_value.materialize_f32.return_value.search.return_value = result
        self.spec = mock.Mock(return_value=object())
        for patch in (
            mock.patch.dict(sys.modules, {"arbolearn_native": self.native}),
            mock.patch.object(take_away, "find_spec", self.spec),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def reject(self, message, *options):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as stop:
            run_cli(*options)
        self.assertEqual(stop.exception.code, 2)
        self.assertIn(message, errors.getvalue())

    def uses_jax(self, *options):
        with mock.patch.object(take_away, "jax_search") as search:
            run_cli(*options)
        self.native.Table.assert_not_called()
        search.assert_called_once()

    def test_default_keeps_f64(self):
        self.assertIn("Rust CPU f64 (worker limit 1), 1 trees", run_cli())
        self.table.search.assert_called()
        self.table.to_f32.assert_not_called()

    def test_cpu_workers_override_automatic_device_selection(self):
        self.native.cuda_count.return_value = 1
        for backend in ("native", "auto", "materialized"):
            with self.subTest(backend=backend):
                label = run_cli("--backend", backend, "--workers", "4")
                self.assertIn("Rust CPU f64 (worker limit 4)", label)
        self.native.cuda_count.assert_not_called()
        self.assertIn("Rust CUDA f64", run_cli())
        self.reject("--workers is for CPU", "--device", "gpu", "--workers", "4")

    def test_f32_devices_arguments_and_labels(self):
        for backend in ("auto", "native", "materialized"):
            for gpu in (False, True):
                for on in (False, True):
                    with self.subTest(backend=backend, gpu=gpu, compensated=on):
                        self.check_f32(backend, gpu, on)

    def check_f32(self, backend, gpu, compensated):
        self.native.cuda_count.return_value = int(gpu)
        self.table.reset_mock()
        options = ["--device", "gpu"] if gpu else ["--workers", "4"]
        kind = "f32"
        if compensated:
            options.append("--compensated")
            kind = "f32 compensated"
        report = run_cli("--backend", backend, "--precision", "f32", *options)
        build, suffix = self.native.F32Table, ""
        if backend == "materialized":
            build = self.native.Recurrent.return_value.materialize_f32
            suffix = " with materialized Python rules"
        used = build.call_args.kwargs
        self.assertEqual(used["cuda"], 0 if gpu else None)
        self.assertEqual(used["workers"], 1 if gpu else 4)
        self.assertIs(used["compensated"], compensated)
        self.native.Table.assert_not_called()
        self.native.Recurrent.return_value.materialize.assert_not_called()
        self.table.to_f32.assert_not_called()
        self.table.search.assert_not_called()
        label = f"Rust CUDA {kind}" if gpu else f"Rust CPU {kind} (worker limit 4)"
        self.assertEqual(report.splitlines()[0], f"{label}{suffix}, 1 trees")

    def test_auto_uses_jax_without_native_support(self):
        single = ("--precision", "f32")
        self.uses_jax("--backend", "jax", *single)
        self.uses_jax("--backend", "auto", "--device", "tpu", *single)
        self.uses_jax("--backend", "auto", "--device", "gpu", *single)
        self.spec.return_value = None
        self.uses_jax("--backend", "auto", *single)
        self.reject(
            "--compensated requires", "--backend", "auto", "--compensated", *single
        )

    def test_default_requires_rust_even_with_jax_installed(self):
        with mock.patch.object(take_away, "jax_search") as search:
            self.reject("native GPU search requires", "--device", "gpu")
            self.reject("use --backend jax for TPU", "--device", "tpu")
            self.spec.return_value = None
            self.reject("install the Rust extension")
            self.reject("install the Rust extension", "--precision", "f32")
            search.assert_not_called()

    def test_explicit_jax_does_not_probe_the_rust_extension(self):
        self.spec.side_effect = AssertionError("unexpected extension lookup")
        self.uses_jax("--backend", "jax")

    def test_missing_reference_shows_the_checkout_install_command(self):
        jax = SimpleNamespace(numpy=object())
        for modules in (
            {"jax": None},
            {"jax": jax, "jax.numpy": jax.numpy, "arbolearn_jax": None},
        ):
            with mock.patch.dict(sys.modules, modules):
                self.reject("python -m pip install ./research/jax", "--backend", "jax")

    def test_older_extension_without_f32(self):
        table = mock.Mock(spec=["search"])
        del self.native.F32Table
        self.native.Table = mock.Mock(spec=[], return_value=table)
        self.uses_jax("--backend", "auto", "--precision", "f32")
        self.reject("does not support f32", "--precision", "f32")
        self.reject("does not support f32", "--backend", "native", "--precision", "f32")

    def test_invalid_combinations(self):
        single = ("--precision", "f32")
        self.reject("live callback requires f64", "--backend", "callback", *single)
        self.reject("--compensated requires", "--compensated")
        for backend in ("native", "materialized", "callback", "jax"):
            self.reject("--compensated requires", "--backend", backend, "--compensated")
        self.reject(
            "--compensated requires", "--backend", "jax", "--compensated", *single
        )

    def test_legacy_extension_converts_existing_tables(self):
        del self.native.F32Table
        del self.native.Recurrent.return_value.materialize_f32
        for backend in ("native", "materialized"):
            self.table.reset_mock()
            run_cli("--backend", backend, "--precision", "f32", "--compensated")
            self.table.to_f32.assert_called_once_with(compensated=True)

    def test_conversion_error_is_reported(self):
        del self.native.F32Table
        self.table.to_f32.side_effect = ValueError("out of range")
        self.reject("out of range", "--backend", "native", "--precision", "f32")


if __name__ == "__main__":
    unittest.main()
