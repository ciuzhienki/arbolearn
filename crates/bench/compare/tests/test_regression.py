"""Check paired run decisions without loading either compute backend."""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

import _isolated
from _isolated import gpu_mib
from _regression.paired import (
    apply_holm,
    baseline_data,
    compare_blocks,
    interval,
    summarize,
)
from _regression.workloads import CASES, workloads
from regression import check_outputs, measure, parse_args, requested, same_output


class WorkerResults(unittest.TestCase):
    @staticmethod
    def run_worker(call):
        case = Mock()
        case.build.return_value = call
        pipe = Mock()
        pipe.recv.side_effect = [1, 0]
        with patch.object(_isolated, "peak_mib", return_value=1.0):
            _isolated.measure(pipe, "numpy", case, None, 41, 1, None)
        return pipe.send.call_args.args[0]

    def test_first_result_survives_reuse_of_the_same_buffer(self):
        shared = np.ones(2)
        _, (snapshot,) = self.run_worker(lambda: shared)
        self.assertFalse(np.shares_memory(snapshot, shared))
        values = iter((1, 1, 2))

        def reuse():
            shared[:] = next(values)
            return shared

        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.run_worker(reuse)
        np.testing.assert_array_equal(snapshot, [1.0, 1.0])

    def test_dtype_drift_is_rejected_even_if_values_match(self):
        values = iter((np.ones(2), np.ones(2, dtype=np.float32)))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.run_worker(lambda: next(values))

    def test_partial_or_malformed_blocks_fail_even_without_a_peer(self):
        args = parse_args(["--native-only", "--blocks", "1", "--repeat", "2"])
        for bad in ([1], [1, 2, 3], [1, True], [1, 2.0], [1, 0], None):
            with (
                self.subTest(bad=bad),
                patch("regression.worker") as worker,
                self.assertRaisesRegex(ValueError, "invalid rust timing block"),
            ):
                worker.return_value.__enter__.return_value.side_effect = [bad, ({}, ())]
                measure(CASES["one"], args)

    def test_numpy_replays_targets_and_traces_without_compute_backends(self):
        with patch.dict(sys.modules, jax=None, rlax=None, arbolearn_native=None):
            for name in (
                "one",
                "double",
                "masked",
                "tree-backup",
                "retrace",
                "trajectory",
                "segments",
            ):
                case = CASES[name]
                actual = _isolated.fields(case.build("numpy", None, 42)())
                replay = _isolated.fields(case.build("numpy", None, 42)())
                errors = check_outputs(case, actual, replay)
                self.assertEqual(max(errors.values()), 0.0)


class Comparison(unittest.TestCase):
    def test_native_bits_include_zero_sign_type_and_shape_but_ignore_strides(self):
        x = np.zeros((2, 3), dtype=np.float64)
        self.assertTrue(same_output(x, np.asfortranarray(x)))
        self.assertFalse(same_output(x, -x))
        self.assertFalse(same_output(x, x.view(np.uint64)))
        self.assertFalse(same_output(x, x.T))

    def test_scan_plans_separate_orders_without_repeating_other_work(self):
        selected = ["one", "segments", "forest", "actions"]
        args = parse_args(["--case", *selected])
        cases = dict(
            workloads(args.case, native_only=False, scan_order=args.scan_order)
        )
        self.assertEqual(
            list(cases),
            [
                "one",
                "segments-serial",
                "segments-parallel",
                "forest",
                "actions-serial",
                "actions-parallel",
            ],
        )
        for name in ("segments", "actions"):
            for order in ("serial", "parallel"):
                self.assertEqual(
                    cases[f"{name}-{order}"], CASES[name]._replace(scan_order=order)
                )
        native = dict(workloads(selected, native_only=True, scan_order="both"))
        self.assertEqual(list(native), selected)
        parallel = dict(workloads(selected, native_only=False, scan_order="parallel"))
        self.assertEqual(len(parallel), len(selected))
        self.assertIn("actions-parallel", parallel)

    def test_holm_controls_both_metrics_and_both_comparators(self):
        def slower(n, k):
            return compare_blocks([[2]] * k + [[1]] * (n - k), [[1]] * n)

        data = {"x": {"paired": slower(12, 12), "previous": slower(12, 10)}}
        self.assertEqual(data["x"]["previous"]["median"]["p"], 79 / 4096)
        self.assertEqual(
            apply_holm(data),
            [
                "x/paired/median",
                "x/paired/p95",
                "x/previous/median",
                "x/previous/p95",
            ],
        )
        data["y"] = {"paired": slower(12, 6)}
        self.assertEqual(apply_holm(data), ["x/paired/median", "x/paired/p95"])
        self.assertEqual(data["x"]["previous"]["median"]["holm_p"], 4 * 79 / 4096)
        self.assertFalse(data["x"]["previous"]["median"]["regression"])

    def test_baseline_checks_work_inputs_and_block_structure(self):
        args = parse_args(
            [
                "--native-only",
                "--baseline",
                "past.json",
                "--gate",
                "--case",
                "one",
                "--workers",
                "3",
            ]
        )
        cases = requested(args)
        self.assertEqual(cases["one"].workers, 3)
        current = dict.fromkeys(
            (
                "version",
                "platform",
                "python",
                "cpu_affinity",
                "threads",
                "preallocate",
                "accelerator",
            ),
            1,
        )
        current["options"] = {
            k: v for k, v in vars(args).items() if k not in {"json", "baseline"}
        }
        times = [[5] * args.repeat for _ in range(args.blocks)]
        rust = {"blocks_ns": times, "peak_mib": 30.5, "numpy": "2"}
        past = {
            **current,
            "results": {"one": {"case": cases["one"].metadata(), "rust": rust}},
        }

        def read():
            with patch.object(Path, "read_text", return_value=json.dumps(past)):
                return baseline_data(Path("past.json"), current, cases)

        self.assertEqual(read()["one"], rust)
        # A present null explicitly requests CPU. A missing device is ambiguous.
        options = current["options"].copy()
        del options["cuda"]
        with (
            patch.dict(past, options=options),
            self.assertRaisesRegex(ValueError, "cuda"),
        ):
            read()
        for key, replacement in [("native_only", 1), ("workers", 3.0)]:
            options = current["options"] | {key: replacement}
            with (
                patch.dict(past, options=options),
                self.assertRaisesRegex(ValueError, key),
            ):
                read()
        with (
            patch.dict(past["results"]["one"]["case"], rows=True),
            self.assertRaisesRegex(ValueError, "case"),
        ):
            read()
        for changes in (
            {"peak_mib": True},
            {"peak_mib": float("inf")},
            {"numpy": True},
            {"blocks_ns": None},
            {"blocks_ns": [None] * args.blocks},
        ):
            with (
                patch.dict(rust, changes),
                self.assertRaisesRegex(ValueError, "timings"),
            ):
                read()
        for key in ("platform", "cpu_affinity", "threads", "accelerator"):
            with patch.dict(past, {key: 0}), self.assertRaises(ValueError):
                read()
        with (
            patch.dict(past, {"options": {**current["options"], "seed": 1}}),
            self.assertRaises(ValueError),
        ):
            read()
        with (
            patch.dict(past["results"]["one"], {"case": {}}),
            self.assertRaises(ValueError),
        ):
            read()
        times[0][0] = 0
        with self.assertRaises(ValueError):
            read()
        times[0].clear()
        with self.assertRaises(ValueError):
            read()

    def test_bounds_are_order_statistics(self):
        self.assertIsNone(interval([1, 2, 3, 4, 5]))
        self.assertEqual(interval(list(range(6))), (0, 5))
        self.assertEqual(interval(list(reversed(range(12)))), (2, 9))

    def test_median_bounds_cover_the_whole_timing_family(self):
        rust = [[i] * 23 for i in range(1, 15)]
        peer = [[10] * 23] * 14
        trials = {
            str(i): {
                "paired": compare_blocks(rust, peer),
                "previous": compare_blocks(peer, rust),
            }
            for i in range(3)
        }
        apply_holm(trials)
        for test in trials.values():
            for metric in ("median", "p95"):
                current, baseline = test["paired"][metric], test["previous"][metric]
                self.assertEqual(current["family_size"], 12)
                self.assertEqual(current["family_interval"], (0.2, 1.3))
                self.assertEqual(baseline["family_interval"], (10 / 13, 5))
                self.assertLess(current["interval"][1], current["family_interval"][1])
                self.assertFalse(current["regression"])

    def test_insufficient_pairs_do_not_imply_equivalence(self):
        trial = {"paired": compare_blocks([[8]] * 6, [[8]] * 6)}
        self.assertEqual(apply_holm({"trial": trial}), [])
        for result in trial["paired"].values():
            self.assertEqual(result["interval"], (1.0, 1.0))
            self.assertIsNone(result["family_interval"])
            self.assertEqual(result["holm_p"], 1.0)
        for count in [False, 0, -1, 1.5]:
            with self.subTest(count=count), self.assertRaises(ValueError):
                interval([1.0], comparisons=count)
        for inputs in [(1e-290, 1e290), (1e290, 1e-290)]:
            with self.assertRaises(ValueError):
                compare_blocks([[inputs[0]]], [[inputs[1]]])

    def test_pooled_tail_can_come_from_a_minority_of_blocks(self):
        data = [[9] * 20 for _ in range(10)]
        data[2] = [9] * 9 + [13] * 3 + [14] * 8
        out = summarize(data, 1)
        self.assertEqual(out["p95_us"], 0.013)
        self.assertEqual(
            out["pooled_p95"],
            {
                "cutoff_ns": 13,
                "equal_by_block": [0, 0, 3, 0, 0, 0, 0, 0, 0, 0],
                "above_by_block": [0, 0, 8, 0, 0, 0, 0, 0, 0, 0],
            },
        )
        pairs = compare_blocks(data, [[10] * 20] * 10)
        self.assertEqual(pairs["p95"]["median_ratio"], 0.9)
        self.assertEqual(data[2][0], 9)
        tied = summarize([[8, 8], [8, 8]], 2)["pooled_p95"]
        self.assertEqual(tied["equal_by_block"], [2, 2])
        self.assertEqual(tied["above_by_block"], [0, 0])

    def test_tail_regression_despite_faster_median(self):
        rust = [[9] * 18 + [11, 30]] * 12
        jax = [[10] * 20] * 12
        data = compare_blocks(rust, jax)
        self.assertTrue(data["p95"]["slower"])
        self.assertFalse(data["median"]["slower"])
        self.assertEqual(data["p95"]["interval"], (1.1, 1.1))
        self.assertEqual(summarize(rust, 18)["per_second"], 2e9)
        self.assertEqual(summarize(rust, 18)["p95_us"], 0.011)

    def test_isolated_slow_blocks_do_not_force_a_failure(self):
        data = compare_blocks([[40]] * 2 + [[10]] * 10, [[10]] * 12)
        self.assertEqual(data["median"]["interval"], (1, 1))
        self.assertFalse(data["median"]["slower"])
        self.assertIsNone(compare_blocks([[40]], [[10]])["median"]["slower"])

    def test_incomplete_results_rejected(self):
        for left, right in [
            ([], []),
            ([[]], [[]]),
            ([[1]], []),
            ([[1]], [[1, 1]]),
            ([[0]], [[1]]),
        ]:
            with self.assertRaises(ValueError):
                compare_blocks(left, right)
        for bad in (True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                compare_blocks([[1, bad]], [[1, 1]])
            with self.assertRaises(ValueError):
                summarize([[1, bad]], 1)
        with self.assertRaises(ValueError):
            summarize([[1], []], 1)
        for options in (
            ["--case", "one", "one"],
            ["--gate", "--blocks", "5"],
            ["--gate", "--repeat", "19"],
            ["--native-only", "--gate"],
            ["--workers", "0"],
            ["--cuda", "0", "--workers", "2"],
            ["--baseline", "past.json", "--json", "past.json"],
            ["--baseline", "past.json", "--against-native", "."],
            ["--against-native", "nonexistent"],
            ["--gate", "--blocks", "9"],
            ["--gate", "--blocks", "10", "--baseline", "past.json"],
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(options)

    def test_invalid_probabilities_fail_before_any_holm_decisions(self):
        for p in (True, -0.01, 1.01, float("nan"), float("inf")):
            valid = {"p": 0.01}
            cases = {"one": {"paired": {"median": valid, "p95": {"p": p}}}}
            with self.subTest(p=p), self.assertRaises(ValueError):
                apply_holm(cases)
            self.assertEqual(valid, {"p": 0.01})

    def test_device_residency_only_counts_the_matching_worker(self):
        with patch("subprocess.check_output", return_value="4, 3\n5, 6\n4, 9"):
            self.assertEqual(gpu_mib(4), 12)
            self.assertIsNone(gpu_mib(9))
        with patch("subprocess.check_output", return_value="4, [N/A]"):
            self.assertIsNone(gpu_mib(4))

    def test_output_contract_rejects_broadcasts_nan_and_lower_precision(self):
        case = CASES["one"]
        expected = (np.ones(1),)
        for other in (np.ones((1, 1)), np.asarray([np.nan]), np.ones(1, np.float32)):
            with self.assertRaises(ValueError):
                check_outputs(case, (other,), expected)
        with self.assertRaises(ValueError):
            check_outputs(case, expected, ())
        with self.assertRaises(AssertionError):
            check_outputs(case, (np.zeros(1),), expected)

    def test_control_flow_is_exact_even_when_values_match(self):
        case = CASES["single-tree"]
        reference = (
            np.zeros(1, int),
            np.array([[10, 6]]),
            np.zeros((1, 1)),
            np.array([[0.5, 0.5]]),
            np.zeros((1, 1)),
            np.zeros((1, 2, 1)),
        )
        self.assertEqual(len(check_outputs(case, reference, reference)), 6)
        actual = (reference[0], np.array([[9, 7]]), *reference[2:])
        with self.assertRaises(AssertionError):
            check_outputs(case, actual, reference)


if __name__ == "__main__":
    unittest.main()
