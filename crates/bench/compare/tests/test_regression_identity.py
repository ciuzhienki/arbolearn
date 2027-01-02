"""Input identity and visit accounting without importing a planning backend."""

import contextlib
import io
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

import _isolated
import affine
import regression
from _regression.identity import affine_digest
from _regression.workloads import CASES, TREE_CASES


class AffineIdentity(unittest.TestCase):
    def test_logical_content_shape_dtype_and_options(self):
        initial = affine.panel(9, 3, shuffled=True)
        params = affine.coefficients()
        options = {"rule": "uct", "budget": 32, "max_depth": 24}
        digest = affine_digest(initial, params, options)
        self.assertRegex(digest, "^[0-9a-f]{64}$")
        self.assertEqual(
            digest,
            affine_digest(
                np.asfortranarray(initial),
                tuple(map(np.asfortranarray, params)),
                dict(reversed(options.items())),
            ),
        )
        for change in ({"rule": "puct"}, {"max_depth": 23}, {"candidates": 0}):
            self.assertNotEqual(
                digest, affine_digest(initial, params, options | change)
            )
        for array in (initial[::-1], initial.reshape(3, 6), initial.astype("f4")):
            self.assertNotEqual(digest, affine_digest(array, params, options))
        for i in range(4):
            inputs = [x.copy() for x in (initial, *params)]
            inputs[i].flat[0] = np.nextafter(inputs[i].flat[0], np.inf)
            self.assertNotEqual(digest, affine_digest(inputs[0], inputs[1:], options))
        with self.assertRaises(ValueError):
            affine_digest(initial.astype(object), params, options)

    def test_every_rule_and_model_reports_the_inputs_actually_passed(self):
        seen = set()
        with (
            patch.object(affine, "jax_call") as calls,
            patch.object(affine, "numpy_model"),
            patch.object(affine, "formula_model"),
            patch.dict(sys.modules, arbolearn_native=SimpleNamespace(Affine=Mock())),
        ):
            for name, case in TREE_CASES.items():
                with self.subTest(case=name):
                    info = {}
                    case.build("jax", None, 31, metadata=info)
                    digest = info["workload_sha256"]
                    self.assertEqual(digest, affine_digest(*calls.call_args.args))
                    self.assertNotIn(digest, seen)
                    seen.add(digest)
                    for engine in ("rust", "numpy"):
                        peer = {}
                        case.build(engine, None, 31, metadata=peer)
                        self.assertEqual(digest, peer["workload_sha256"])
                    case.build("jax", None, 32, metadata=info)
                    self.assertNotEqual(digest, info["workload_sha256"])

    def test_matching_invalid_actions_or_distributions_still_fail(self):
        case = CASES["single-tree"]
        for action, policy, message in (
            (-1, [1.0, 0.0], "action"),
            (2, [1.0, 0.0], "action"),
            (0, [0.2, 0.5], "probabilities"),
            (0, [1.0001, -0.0001], "probabilities"),
        ):
            report = (
                np.array([action]),
                np.array([[8, 8]]),
                np.zeros((1, 1)),
                np.array([policy]),
                np.zeros((1, 1)),
                np.zeros((1, 2, 1)),
            )
            with (
                self.subTest(action=action, policy=policy),
                self.assertRaisesRegex(ValueError, message),
            ):
                regression.check_outputs(case, report, report)

    def test_jax_representations_do_not_duplicate_native_comparisons(self):
        for name in ("uct-binary-formula", "root-tracking-multi-packed"):
            with (
                self.subTest(name=name),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                regression.parse_args(["--native-only", "--case", name])

    def test_each_root_must_spend_its_own_budget(self):
        case = CASES["single-tree"]._replace(rows=2, width=2)
        for counts in (
            np.array([[1, 0], [2, 1]]),  # Same total as two full rows.
            np.array([[1, 1], [-1, 3]]),
            np.array([[1, 1], [2**64 - 1, 3]], dtype=np.uint64),
        ):
            report = (
                np.zeros(2, dtype=int),
                counts,
                np.zeros((2, 1)),
                np.zeros((2, 2)),
                np.zeros((2, 1)),
                np.zeros((2, 2, 1)),
            )
            with (
                self.subTest(counts=counts),
                self.assertRaisesRegex(ValueError, "visits"),
            ):
                regression.check_outputs(case, report, report)


class IsolatedIdentity(unittest.TestCase):
    def test_disabled_jit_rejected_in_driver_and_worker(self):
        with patch.dict(os.environ, JAX_DISABLE_JIT="True"):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                regression.parse_args([])
            self.assertTrue(regression.parse_args(["--native-only"]).native_only)
        # An effective setting also matters if the environment did not request it.
        jax = SimpleNamespace(config=SimpleNamespace(jax_disable_jit=True))
        case = Mock()
        with (
            patch.dict(sys.modules, jax=jax),
            patch.object(_isolated, "peak_mib", return_value=1.0),
            self.assertRaisesRegex(ValueError, "require JIT"),
        ):
            _isolated.measure(Mock(), "jax", case, None, 31, 1, None)
        case.build.assert_not_called()

    def test_worker_metadata_and_three_argument_builders(self):
        def build(engine, cuda, seed, *, metadata):
            metadata["workload_sha256"] = "a" * 64
            return lambda: np.ones(1)

        affine_case = SimpleNamespace(is_affine=True, build=build)
        plain_case = SimpleNamespace(
            build=lambda engine, cuda, seed: lambda: np.ones(1)
        )
        for case in (plain_case, affine_case):
            pipe = Mock()
            pipe.recv.return_value = 0
            with patch.object(_isolated, "peak_mib", return_value=1.0):
                _isolated.measure(pipe, "numpy", case, None, 31, 1, None)
            info, _ = pipe.send.call_args.args[0]
            self.assertEqual("workload_sha256" in info, case is affine_case)

    def test_live_workers_must_agree_before_comparing_timings(self):
        args = regression.parse_args(["--repeat", "1", "--blocks", "1"])
        with (
            patch("regression.worker") as worker,
            patch("regression.compare_blocks") as compare,
            self.assertRaisesRegex(ValueError, "mismatched workload_sha256"),
        ):
            peers = [
                Mock(side_effect=[[100], ({"workload_sha256": symbol * 64}, ())])
                for symbol in ("a", "b")
            ]
            worker.side_effect = map(contextlib.nullcontext, peers)
            regression.measure(CASES["single-tree"], args)
        compare.assert_not_called()

    def test_native_only_checks_the_oracle_before_replay(self):
        args = regression.parse_args(
            ["--native-only", "--repeat", "1", "--blocks", "1"]
        )
        replay = Mock()

        def build(engine, cuda, seed, *, metadata):
            metadata["workload_sha256"] = "b" * 64
            return replay

        case = CASES["single-tree"]
        with (
            patch.object(type(case), "build", side_effect=build),
            patch("regression.worker") as worker,
            self.assertRaisesRegex(ValueError, "mismatched workload_sha256"),
        ):
            worker.return_value.__enter__.return_value.side_effect = [
                [100],
                ({"workload_sha256": "a" * 64}, ()),
            ]
            regression.measure(case, args)
        replay.assert_not_called()

    def test_matching_descriptions_cannot_hide_changed_baseline_inputs(self):
        with (
            patch.dict(os.environ),
            patch.object(os, "sched_getaffinity", return_value={0}, create=True),
            patch.object(os, "sched_setaffinity", create=True),
            patch("regression.baseline_data") as past,
            patch("regression.measure") as current,
            self.assertRaisesRegex(ValueError, "mismatched workload_sha256"),
        ):
            past.return_value = {"forest": {"workload_sha256": "a" * 64}}
            current.return_value = {"rust": {"workload_sha256": "b" * 64}}
            regression.main(
                ["--native-only", "--case", "forest", "--baseline", "old.json"]
            )
