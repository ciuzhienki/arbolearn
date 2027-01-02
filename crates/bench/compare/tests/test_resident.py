"""Audit memory, latency and all columns on the resident search path."""

import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from othello_fit import resident


class Resident(unittest.TestCase):
    def test_report_imports_without_the_optional_jax_runtime(self):
        with patch.dict(sys.modules, {"jax": None}):
            for name in ("othello_fit", "othello_fit.paired", "othello_fit.resident"):
                sys.modules.pop(name, None)
            from othello_fit import initialize
            from othello_fit import resident as offline

            self.assertEqual(offline.latency([3, 1, 2]), (2, 3))
            with self.assertRaises(ModuleNotFoundError) as caught:
                initialize(2, 1)
            self.assertEqual(caught.exception.name, "jax")

    def test_performance_gates_require_a_gpu_before_reading_or_launching(self):
        jax = Mock()
        jax.devices.return_value = [SimpleNamespace(platform="cpu")]
        with (
            patch.dict(sys.modules, {"jax": jax}),
            patch.object(resident, "check_files", return_value=[]) as run,
        ):
            for flags in (
                ["--require-no-slower"],
                ["--require-no-larger"],
                ["--paired-runner", "othello"],
            ):
                with (
                    self.subTest(flags=flags),
                    contextlib.redirect_stderr(io.StringIO()) as error,
                    self.assertRaises(SystemExit),
                ):
                    resident.main([*flags, "board.json"])
                self.assertIn("JAX on GPU", error.getvalue())
            run.assert_not_called()
            resident.main(["--strict", "board.json"])
            run.assert_called_once()
            self.assertFalse(run.call_args.args[1])
            jax.default_device.assert_not_called()

    def test_gate_pins_the_first_gpu_even_with_multiple_visible_devices(self):
        jax = Mock()
        first = SimpleNamespace(platform="gpu", id=0)
        jax.devices.return_value = [first, SimpleNamespace(platform="gpu", id=1)]
        jax.default_device.return_value = contextlib.nullcontext()
        with (
            patch.dict(sys.modules, {"jax": jax}),
            patch.object(resident, "check_files", return_value=[]) as run,
        ):
            resident.main(["--require-no-slower", "board.json"])
            jax.default_device.assert_called_once_with(first)
            run.assert_called_once()
            self.assertTrue(run.call_args.args[1])

    def test_storage_counts_the_tree_once_and_subtracts_shared_bytes(self):
        native = {
            "batch": 3,
            "tree_bytes": 120,
            "workspace_bytes": 180,
            "inference_bytes": 200,
        }
        stats = SimpleNamespace(
            argument_size_in_bytes=320,
            output_size_in_bytes=12,
            temp_size_in_bytes=370,
            alias_size_in_bytes=4,
        )
        result = resident.storage(native, stats)
        self.assertEqual(result["jax_working_bytes"], 378)
        self.assertEqual(result["rust_working_bytes"], 392)
        stats.alias_size_in_bytes = 13
        with self.assertRaises(ValueError):
            resident.storage(native, stats)
        with self.assertRaises(ValueError):
            resident.storage(native, None)

    def test_empty_compiler_scratch_and_aliases_are_valid(self):
        native = {
            "batch": 1,
            "tree_bytes": 120,
            "workspace_bytes": 180,
            "inference_bytes": 200,
        }
        stats = SimpleNamespace(
            argument_size_in_bytes=320,
            output_size_in_bytes=np.uint64(4),
            temp_size_in_bytes=0,
            alias_size_in_bytes=0,
        )
        result = resident.storage(native, stats)
        self.assertEqual(result["jax_working_bytes"], 4)
        self.assertEqual(result["rust_working_bytes"], 384)
        for key in native:
            for wrong in (None, 0, -1, True, 1.5):
                with self.subTest(key=key, wrong=wrong), self.assertRaises(ValueError):
                    resident.storage(native | {key: wrong}, stats)
        with self.assertRaises(ValueError):
            resident.storage(native | {"workspace_bytes": native["tree_bytes"]}, stats)
        for wrong in (False, -1, 0.5, np.inf):
            stats.temp_size_in_bytes = wrong
            with self.assertRaises(ValueError):
                resident.storage(native, stats)

    def test_match_both_players_and_each_action(self):
        row = {
            "improved": [0.25, 0.75],
            "policy_value": [0.5, -0.5],
            "value": [0.75, -0.75],
            "qvalues": [-1.0, 1.0, 1.0, -1.0],
        }
        actual = SimpleNamespace(
            improved=[[0.25, 0.75]],
            policy_value=[[0.5, -0.5]],
            value=[[0.75, -0.75]],
            qvalues=[[[-1.0, 1.0], [1.0, -1.0]]],
        )
        errors = resident.discrepancies(row, actual, 1, 2, True)
        self.assertEqual(list(errors.values()), [0.0] * 4)
        for field, values in row.items():
            with self.subTest(field=field):
                altered = {**row, field: values[:-1] + [values[-1] + 0.01]}
                with self.assertRaises(AssertionError):
                    resident.discrepancies(altered, actual, 1, 2, True)
                altered[field][-1] = np.nan
                with self.assertRaises(ValueError):
                    resident.discrepancies(altered, actual, 1, 2, False)
        del row["qvalues"], row["value"]
        self.assertEqual(len(resident.discrepancies(row, actual, 1, 2, True)), 2)

    def test_queued_latency_cannot_borrow_a_faster_graph_measurement(self):
        case = {
            "queued_time": {"median_ms": 1.5, "p95_ms": 2.2},
            "device_time": {"median_ms": 1.0, "p95_ms": 2.0},
            "jax_time": {"median_ms": 1.6, "p95_ms": 2.1},
        }
        self.assertEqual(resident.regressions(case), ["p95_ms"])
        case["queued_time"] = {"median_ms": 1.7, "p95_ms": 2.1}
        self.assertEqual(resident.regressions(case), ["median_ms"])
        del case["queued_time"]
        self.assertEqual(resident.regressions(case), [])

    def test_random_player_ids_change_only_the_last_axis(self):
        cases = [
            {"moves": [9, 64], "player": 0},
            {"moves": [15], "player": 1},
            {"moves": [23]},
        ]
        swaps = resident.player_swaps(cases, [0, 0, 1])
        np.testing.assert_array_equal(swaps, [False, True, False])
        row = {
            "improved": [0.25, 0.75] * 3,
            "policy_value": [0.1, 0.2] * 3,
            "value": [-1.0, 0.5] * 3,
            "qvalues": [1.0, 0.5, -1.0, 0.0] * 3,
        }
        actual = SimpleNamespace(
            improved=[[0.25, 0.75]] * 3,
            policy_value=[[0.1, 0.2], [0.2, 0.1], [0.1, 0.2]],
            value=[[-1.0, 0.5], [0.5, -1.0], [-1.0, 0.5]],
            qvalues=[
                [[1.0, 0.5], [-1.0, 0.0]],
                [[0.5, 1.0], [0.0, -1.0]],
                [[1.0, 0.5], [-1.0, 0.0]],
            ],
        )
        errors = resident.discrepancies(row, actual, 3, 2, True, swaps=swaps)
        self.assertEqual(list(errors.values()), [0.0] * 4)
        for invalid in [[0], [1, 2, 0], [0, -1, 1], [0.5, 1, 0]]:
            with self.assertRaises(ValueError):
                resident.player_swaps(cases, invalid)
        cases[0]["player"] = 1
        with self.assertRaises(ValueError):
            resident.player_swaps(cases, [0, 1, 1])
        actual.qvalues[1][0][1] = 0.5
        with self.assertRaises(AssertionError):
            resident.discrepancies(row, actual, 3, 2, True, swaps=swaps)

    def test_p95_nearest_rank_and_invalid_times(self):
        self.assertEqual(resident.latency(range(20, 0, -1)), (10.5, 19))
        for samples in [[], [0], [True, 2.0], [2.0, np.nan], [np.inf, 3.0]]:
            with self.assertRaises(ValueError):
                resident.latency(samples)

    def test_paired_statistics_keep_both_orders_and_raw_samples(self):
        called = []

        def engine(name, delay):
            def call(n):
                called.append(name)
                return [delay] * n

            return call

        report = resident.paired.alternate(engine("R", 4.5), engine("J", 5), 12, 3)
        self.assertEqual("".join(called), "RJJR" * 6)
        self.assertEqual(report["samples_ms"]["queued"], [[4.5] * 3] * 12)
        self.assertEqual(report["bootstrap_95_ms"], [-0.5, -0.5])
        self.assertEqual(report["faster_pairs"], 12)
        self.assertEqual(
            resident.regressions(
                {
                    "queued_time": {"median_ms": 4.5, "p95_ms": 4.5},
                    "jax_time": {"median_ms": 5.0, "p95_ms": 5.0},
                }
            ),
            [],
        )

    def test_paired_blocks_reject_short_or_invalid_runs(self):
        for blocks, size in [(0, 1), (3, 1), (5, 1), (4, 0), (4, 10001)]:
            with self.assertRaises(ValueError):
                resident.paired.validate(blocks, size)
        for samples in [[], [0], [np.nan], [np.inf], [1, 1], [[1]]]:
            with self.assertRaises(ValueError):
                resident.paired.alternate(
                    lambda n: [1], lambda n, row=samples: row, 4, 1
                )
