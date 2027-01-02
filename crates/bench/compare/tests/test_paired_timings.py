"""Check the latency counts used to compare root and trajectory batches."""

import contextlib
import io
import json
import sys
import unittest
from collections import Counter, namedtuple
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

from _regression.paired import baseline_data
from _regression.workloads import CASES
from _targets.timing import expected_pairs
from _timing import (
    Comparisons,
    balanced,
    binary_times,
    compare_calls,
    jax_device,
    p95,
    planning_reference,
    selected_calls,
)
from _traces.oracle import state_pairs
from horizon_bench import diagnose
from off_policy import record_scans, scan_pairs
from regression import check_outputs


class HorizonDifferences(unittest.TestCase):
    def setUp(self):
        result = namedtuple("Result", "action visits qvalues")
        self.left = result(np.array([0]), np.array([[2, 0]]), np.zeros((1, 2, 2)))

    def test_reports_visited_and_unvisited_coordinates_separately(self):
        right = self.left._replace(qvalues=np.array([[[0.0, 1e-8], [0.0, 0.0]]]))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            diagnose("test", self.left, right)
        self.assertIn("visited Q: changed 1/2", out.getvalue())
        self.assertIn("unvisited Q: changed 0/2", out.getvalue())

    def test_rejects_changed_decisions_counts_and_nonfinite_values(self):
        for right in (
            self.left._replace(action=np.array([1])),
            self.left._replace(visits=np.array([[1, 1]])),
            self.left._replace(qvalues=np.full((1, 2, 2), np.nan)),
            self.left._replace(qvalues=np.zeros((1, 2, 1))),
        ):
            with (
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(AssertionError),
            ):
                diagnose("test", self.left, right)


class HistoricalAccuracy(unittest.TestCase):
    def read(self, name, **fields):
        case = CASES[name]
        config = {
            "version": 3,
            "platform": "linux",
            "python": "3.12",
            "cpu_affinity": [0],
            "threads": {},
            "preallocate": "false",
            "accelerator": None,
            "options": {
                "blocks": 1,
                "repeat": 1,
                "warmup": 1,
                "workers": 1,
                "cuda": None,
                "native_only": False,
                "seed": 41,
            },
        }
        rust = {"blocks_ns": [[100]], "peak_mib": 7.0, "numpy": "2"}
        if case.is_affine:
            rust["workload_sha256"] = "a" * 64
        row = {"case": case.metadata(), "rust": rust, **fields}
        path = Mock()
        path.read_text.return_value = json.dumps(config | {"results": {name: row}})
        actual = baseline_data(path, config, {name: case})
        self.assertEqual(actual, {name: rust})

    def test_historical_fields_follow_live_output_checks(self):
        for name, case in CASES.items():
            # Exercise each live field contract with tiny synthetic arrays.
            tiny = case._replace(rows=1, width=2)
            if case.operation == "affine":
                data = (
                    np.array([0]),
                    np.array([[2, 0]]),
                    np.zeros((1, 1)),
                    np.array([[1.0, 0.0]]),
                    np.zeros((1, 1)),
                    np.zeros((1, 2, 1)),
                )
            elif case.units[0] == "steps":
                data = (np.zeros((1, 2)),)
            elif case.operation == "policy":
                data = (np.array([[0.25, 0.75]]), np.zeros(1))
            else:
                data = (np.zeros(1),)
            errors = check_outputs(tiny, data, data)
            self.read(name, max_abs_error=errors, control_error=errors)
            for field in errors:
                exact = field in {"action", "visits"}
                at_limit = errors | {field: 0 if exact else 2e-12}
                self.read(name, max_abs_error=at_limit)
                over_limit = errors | {field: 1e-15 if exact else 2.01e-12}
                for key in ("max_abs_error", "control_error"):
                    with (
                        self.subTest(name=name, key=key, field=field),
                        self.assertRaisesRegex(ValueError, f"{key}.{field}"),
                    ):
                        self.read(name, **{key: over_limit})

    def test_timing_only_archive_and_corrupt_error_tables_are_distinct(self):
        self.read("one")
        for bad in (None, {}, [], {"returns": 0}, {"value": 0, "other": 0}):
            with self.subTest(table=bad), self.assertRaises(ValueError):
                self.read("one", max_abs_error=bad)
        for bad in (-1e-15, False, "0", None, float("nan"), float("inf")):
            with self.subTest(error=bad), self.assertRaises(ValueError):
                self.read("retrace", control_error={"returns": bad})
        with self.assertRaises(ValueError):
            self.read("masked", max_abs_error={"value": 0})

    def test_affine_baselines_require_matching_input_evidence(self):
        archived = {"blocks_ns": [[100]], "peak_mib": 7.0, "numpy": "2"}
        self.read("forest", jax={"workload_sha256": "a" * 64})
        with self.assertRaisesRegex(ValueError, "workload_sha256"):
            self.read("forest", rust=archived)
        for field in ("jax", "control"):
            for digest in ("b" * 64, "a" * 63, "g" * 64, True, None):
                with (
                    self.subTest(field=field, digest=digest),
                    self.assertRaisesRegex(ValueError, "workload_sha256"),
                ):
                    self.read("forest", **{field: {"workload_sha256": digest}})


class RustTimingOutput(unittest.TestCase):
    header = "backend=cpu workers=2"

    def parse(self, *rows, cuda=None):
        return binary_times(iter(rows), 1, 0, 3, 2, cuda, required=["table"])

    def timing(self, **changes):
        row = {"name": "table", "batch": 1, "budget": 0, "times_ns": [998, 999, 997]}
        return "timing=" + json.dumps(row | changes)

    def test_raw_nanoseconds_exclude_other_report_lines(self):
        times = self.parse(
            self.header,
            "table first call 0.123 ms",
            self.timing(),
            "table, median 0.001 ms",
        )
        self.assertAlmostEqual(times["table"], 998e-9, places=18)
        self.assertAlmostEqual(times["p95_table"], 999e-9, places=18)

    def test_one_matching_backend_and_complete_warm_series_are_required(self):
        t = self.timing()
        for output in [
            [t],
            [self.header],
            [self.header, self.header, t],
            ["backend=cpu workers=1", t],
            [self.header, t, t],
            [self.header, self.timing(name="other")],
        ]:
            with self.subTest(output=output), self.assertRaises(ValueError):
                self.parse(*output)
        with self.assertRaises(ValueError):
            self.parse(self.header, t, cuda=0)

    def test_invalid_shapes_durations_and_keys_are_rejected(self):
        for changes in [
            {"batch": True},
            {"budget": 1},
            {"batch": 2},
            {"times_ns": [1]},
            {"times_ns": [1, 0, 2]},
            {"times_ns": [1, 2, True]},
            {"times_ns": [1, 2.5, 4]},
            {"name": "p95_table"},
            {"name": None},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.parse(self.header, self.timing(**changes))


class PairedTimings(unittest.TestCase):
    def test_every_case_gets_each_position_and_predecessor(self):
        for n in range(1, 17):
            cases = list(range(n))
            count = 1 + n % 2
            rows = [balanced(cases, i) for i in range(1, count * n + 1)]
            self.assertEqual(balanced(cases, 0), list(range(n)))
            for row in rows:
                self.assertEqual(sorted(row), cases)
            for col in zip(*rows, strict=True):
                self.assertEqual(Counter(col), Counter(cases * count))
            pairs = Counter(pair for row in rows for pair in pairwise(row))
            self.assertEqual(
                pairs, {(x, y): count for x in cases for y in cases if x != y}
            )

    def test_state_scans_cover_both_orders_and_prepared_edges(self):
        ordinary = state_pairs(5, continuous=False)
        self.assertEqual(sum(ordinary.values()), 60)
        self.assertNotIn(("native_path", "serial_path"), ordinary)
        self.assertEqual(ordinary["native_ready", "prefix_edges"], 10)
        self.assertEqual(ordinary["native_ready", "serial_ready"], 10)
        paths = state_pairs(5, continuous=True)
        self.assertEqual(sum(paths.values()), 80)
        self.assertEqual(paths["native_path", "prefix_path"], 10)
        self.assertEqual(paths["native_host", "serial_host"], 10)

    def test_action_scans_match_warmup_and_return_boundaries(self):
        summary = Comparisons()
        pairs = scan_pairs(1)
        self.assertEqual(sum(pairs.values()), 4)
        good = {
            "native fresh": [1, 3, 4],
            "jax fresh": [4, 5, 6],
            "native prepared": [0, 1, 2],
            "jax prepared": [1, 2, 3],
        }
        record_scans(summary, good)
        self.assertEqual(len(summary.regressions(pairs)), 2)
        record_scans(summary, good | {"native prepared": [0, 1, 3.000001]})
        self.assertEqual(len(summary.regressions(pairs)), 1)
        self.assertIn("native prepared vs jax prepared", summary.regressions(pairs)[0])

    def test_joint_result_requires_the_same_case(self):
        summary = Comparisons()
        for a, b, tail_a, tail_b in [
            (1, 2, 5, 4),
            (2, 1, 4, 5),
            (1, 1, 4, 4),
            (1.000001, 1, 4, 4),
        ]:
            summary.record({"a": a, "b": b, "p95_a": tail_a, "p95_b": tail_b}, "a", "b")
        summary.record({"a": 1, "b": 2}, "a", "b")
        summary.record({"a": 1}, "a", "absent")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            summary.report()
        self.assertEqual(
            out.getvalue().strip(),
            "pairs=5 threshold=0.05 faster_a=2 close=2 faster_b=1 "
            "median_no_slower=3 with_p95=4 p95_no_slower=3 both_no_slower=1",
        )

    def test_invalid_pairs_fail_before_changing_the_totals(self):
        summary = Comparisons()
        for data in [
            {"a": 1, "b": 2, "p95_a": 3},
            {"a": 1, "b": 2, "p95_a": 3, "p95_b": float("nan")},
            {"a": float("inf"), "b": 2},
            {"a": -1, "b": 2},
        ]:
            with self.assertRaises(ValueError):
                summary.record(data, "a", "b")
        self.assertEqual(summary.counts, {})

    def test_gate_uses_the_selected_worker_count_and_unrounded_times(self):
        summary = Comparisons()
        times = {"rust": 0.5, "rust_4": 1.0, "jax_host": 1.0}
        times.update({"p95_rust": 1.000001, "p95_rust_4": 1.0, "p95_jax_host": 1.0})
        for name in ("rust", "rust_4"):
            summary.record(times, name, "jax_host")
        self.assertEqual(summary.regressions({("rust_4", "jax_host"): 1}), [])
        for key, count in [("rust", 1), ("rust_4", 2), ("cuda", 1)]:
            self.assertEqual(len(summary.regressions({(key, "jax_host"): count})), 1)
        summary.record({"cuda": 1, "jax_host": 2}, "cuda", "jax_host")
        self.assertTrue(summary.regressions({("cuda", "jax_host"): 1}))
        with self.assertRaises(ValueError):
            summary.regressions({})

    def test_target_matrix_counts_include_each_matching_interface(self):
        def matrix(backend, double=False, fixed=False, values=False):
            return expected_pairs(
                backend, 48, double=double, prepare_only=fixed, values_only=values
            )

        for backend in ("cpu", "cpu_4", "cuda"):
            self.assertEqual(sum(matrix(backend).values()), 192)
            both = matrix(backend, True)
            self.assertEqual(sum(both.values()), 336)
            self.assertEqual(both[backend + "_evaluate", "jax_checked"], 48)
            self.assertEqual(sum(matrix(backend, True, fixed=True).values()), 144)
            self.assertEqual(sum(matrix(backend, True, values=True).values()), 96)
        self.assertIn(("rust_ready_4", "jax_ready_host"), matrix("cpu_4"))
        self.assertIn(("cuda_ready_host", "jax_ready_host"), matrix("cuda"))

    def test_search_gate_excludes_cold_calls_and_forced_schedules(self):
        result = namedtuple("Search", "action visits")(np.array([0]), np.array([[1]]))
        # A lower cold time for JAX and a faster alternative Rust schedule must not affect the pair of requested warm times.
        samples = {
            "Rust": iter([20.0, 1.0, 1.0, 1.00001]),
            "Forced": iter([2.0, 0.2, 0.2, 0.2]),
            "JAX": iter([3.0, 1.0, 1.0, 1.0]),
        }
        summary = Comparisons()
        with (
            patch(
                "_timing.milliseconds",
                side_effect=lambda name: (next(samples[name]), result),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            compare_calls(
                "timed",
                ((k, k) for k in samples),
                0.0,
                3,
                comparison=(summary, "Rust", "JAX"),
            )
        pair = ("Rust", "JAX")
        self.assertEqual(summary.counts[pair]["median"], 1)
        self.assertEqual(summary.counts[pair]["both"], 0)
        self.assertTrue(summary.regressions({pair: 1}))

    def test_gate_requires_both_gathered_and_packed_reference_times(self):
        result = namedtuple("Search", "action visits")(np.array([0]), np.array([[1]]))
        samples = {"JAX": 8.0, "warp": 9.0, "JAX-packed": 10.0}
        summary = Comparisons()
        with (
            patch(
                "_timing.milliseconds", side_effect=lambda name: (samples[name], result)
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            compare_calls(
                "paired",
                ((k, k) for k in samples),
                0.0,
                3,
                comparison=(summary, "warp", ("JAX", "JAX-packed")),
            )
        self.assertFalse(summary.regressions({("warp", "JAX-packed"): 1}))
        self.assertTrue(
            summary.regressions({("warp", "JAX"): 1, ("warp", "JAX-packed"): 1})
        )

    def test_each_engine_must_pass_each_reference(self):
        result = namedtuple("Search", "action visits")(np.array([0]), np.array([[1]]))
        samples = {
            "JAX": 8.0,
            "formula": 6.0,
            "arrays": 7.0,
            "CPU": 5.0,
            "excluded": 3.0,
        }
        summary = Comparisons()
        comparison = (summary, ["CPU", "arrays"], ("JAX", "formula"))
        calls = [(k, k) for k in samples]
        chosen = selected_calls(calls, comparison)
        self.assertEqual([k for k, _ in chosen], list(samples)[:-1])
        with (
            patch(
                "_timing.milliseconds", side_effect=lambda name: (samples[name], result)
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            compare_calls("matrix", chosen, 0.0, 3, comparison=comparison)
        self.assertEqual(len(summary.counts), 4)
        issues = summary.regressions(dict.fromkeys(summary.counts, 1))
        self.assertEqual(len(issues), 1)
        self.assertIn("arrays vs formula", issues[0])
        for names in ((), ("CPU", "CPU"), ("CPU", "missing"), ("CPU", "JAX")):
            with self.assertRaises(ValueError):
                selected_calls(calls, (summary, names, "JAX"))

    def test_reference_matches_the_requested_platform_and_index(self):
        jax = Mock()
        cpu = Mock(platform="cpu")
        gpu = [Mock(platform="gpu"), Mock(platform="gpu")]
        jax.devices.return_value = [cpu]
        self.assertIs(jax_device(jax, None), cpu)
        jax.devices.assert_called_once_with("cpu")
        with self.assertRaises(ValueError):
            jax_device(jax, 0)
        jax.devices.return_value = gpu
        for index in [-1, 2]:
            with self.assertRaises(ValueError):
                jax_device(jax, index)
        with (
            patch.dict(sys.modules, jax=jax),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            jax.__version__ = "test"
            jax.default_device.return_value = contextlib.nullcontext()
            with planning_reference(Mock(cuda=1, native_only=False)):
                jax.default_device.assert_called_once_with(gpu[1])
                jax.devices.assert_called_with("gpu")
        with (
            patch.dict(sys.modules, jax=None),
            planning_reference(Mock(cuda=0, native_only=True)),
        ):
            pass

    def test_nearest_rank_at_twenty_repetitions(self):
        for n, expected in [(19, 19), (20, 19), (21, 20)]:
            self.assertEqual(p95(list(range(n, 0, -1))), expected)
