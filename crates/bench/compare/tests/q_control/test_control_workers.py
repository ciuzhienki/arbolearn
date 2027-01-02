"""Control worker protocol, replay validation, and measurement order."""

import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "crates/device/bench"))

import _isolated
import control
import control_results as results


class ProcessMemory(unittest.TestCase):
    def test_report_a_page_snapshot_even_if_it_exceeds_the_peak_counter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "5"
            folder.mkdir()
            (folder / "status").write_text("VmHWM:\t6144 kB\nVmRSS:\t4096 kB\n")
            (folder / "smaps_rollup").write_text(
                "Rss: 8192 kB\nPss: 3072 kB\nAnonymous: 2560 kB\nAnonHugePages: 2048 kB\n"
            )
            with patch.object(_isolated, "Path", return_value=root):
                self.assertEqual(
                    _isolated.process_memory(5),
                    {
                        "peak_mib": 6.0,
                        "resident_mib": 8.0,
                        "anonymous_mib": 2.5,
                        "anon_huge_mib": 2.0,
                    },
                )
                (folder / "smaps_rollup").unlink()
                self.assertEqual(
                    _isolated.process_memory(5),
                    {
                        "peak_mib": 6.0,
                        "resident_mib": None,
                        "anonymous_mib": None,
                        "anon_huge_mib": None,
                    },
                )
                (folder / "status").write_text("VmHWM: unavailable kB\n")
                self.assertIsNone(_isolated.process_memory(5)["peak_mib"])


class Validation(unittest.TestCase):
    problem: ClassVar = {
        "spec": {"steps": 3},
        "live": [0, 2],
        "legal": [[1], [], [2, 0]],
    }

    @staticmethod
    def record():
        return {
            "losses": [1.0, 0.8, 0.6],
            "values": [[2.0], [3.0, 4.0]],
            "times_ns": [12],
        }

    def test_results_validate_observation_order_counts_and_finiteness(self):
        original = self.record()
        self.assertEqual(
            results.validate(original, self.problem, "train", 1).tolist(),
            [2.0, 3.0, 4.0],
        )
        for bad in (
            {"values": [[2.0, 3.0], [4.0]]},
            {"values": [[2.0], [3.0, float("inf")]]},
            {"losses": [float("nan"), 0.0, 1.0]},
            {"losses": [-1.0, 0.0, 1.0]},
            {"losses": [1.0]},
            {"times_ns": []},
            {"times_ns": [0]},
            {"times_ns": [True]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                results.validate(original | bad, self.problem, "train", 1)

    def test_trace_rejects_drift_within_a_worker_including_preconditioning(self):
        initial = self.record()
        q = results.validate(initial, self.problem, "train", 1)
        for field in ("losses", "values"):
            later = self.record()
            if field == "losses":
                later[field][-1] += 0.01
            else:
                later[field][-1][0] += 0.01
            with (
                self.subTest(field=field),
                patch.object(control, "call", return_value=later),
                self.assertRaisesRegex(AssertionError, "unstable"),
            ):
                # One call fills one millisecond of the preconditioning budget.
                initial["times_ns"] = later["times_ns"] = [1_000_000]
                tracker = results.Repeats(initial, q, check=True)
                control.precondition(None, self.problem, "train", 1, tracker)

    def test_first_loss_alone_does_not_validate_an_update(self):
        left = self.record()
        right = self.record()
        right["losses"][1] += 0.01
        with self.assertRaises(AssertionError):
            results.compare_results(left, right, self.problem, "train")
        right = self.record()
        right["losses"][-1] += 0.2
        gap = results.compare_results(left, right, self.problem, "train")
        self.assertAlmostEqual(gap["max_abs_loss"], 0.2)
        with self.assertRaises(AssertionError):
            results.compare_results(
                left, right, self.problem, "train", check_trace=True
            )
        for row in (left, right):
            row["losses"] = [1.0]
        right["values"][0] = [2.1]
        with self.assertRaises(AssertionError):
            results.compare_results(
                left, right, self.problem | {"spec": {"steps": 1}}, "train"
            )

    def test_parameter_probe_keeps_the_delayed_target_separate(self):
        state = {"online": [2.0, 3.0], "target": [1.0, 4.0]}
        self.assertEqual(
            results.compare_weights(state, state, 2), {"online": 0.0, "target": 0.0}
        )
        for bad, error in [
            ([3.0, 4.0], AssertionError),
            ([1.0], ValueError),
            ([float("nan"), 4.0], ValueError),
        ]:
            with self.subTest(bad=bad), self.assertRaises(error):
                results.compare_weights(state, state | {"target": bad}, 2)

    def test_action_change_margins_use_legal_order_and_the_actual_alternative(self):
        before, after = [[8], [2.0, 2.0]], [[8], [1.0, 1.5]]
        change = {"state": 2, "old": 2, "new": 0}
        diff = {"states": [change]}
        results.policy_margins(diff, self.problem, before, after)
        self.assertEqual(change["old_advantage"], 0.0)
        self.assertEqual(change["new_advantage"], 0.5)
        with self.assertRaisesRegex(ValueError, "greedy"):
            results.policy_margins(diff, self.problem, after, before)

    def test_rust_reference_locks_problem_weights_and_data_movement(self):
        spec = {"engine": "burn", "inference": "reuse", "steps": 42, "seed": 123}
        problem = self.problem | {"spec": spec}
        build = {"problem": problem, "weights": [1.0, 2.0], "model_transfer": False}
        peer = build | {
            "problem": problem
            | {"spec": spec | {"engine": "graph", "inference": "upload"}}
        }
        control.validate_reference(build, peer, "graph", "upload")
        for change in (
            {"weights": [1.0, 1.9]},
            {"model_transfer": True},
            {"problem": peer["problem"] | {"live": [0, 1]}},
            {"problem": problem},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                control.validate_reference(build, peer | change, "graph", "upload")
        with self.assertRaisesRegex(ValueError, "inference transfer"):
            control.validate_reference(build, peer, "graph", "resident")


class WorkerLifetime(unittest.TestCase):
    def test_first_operation_precedes_warmup_of_the_other_workload(self):
        self.assertEqual(control.options(["bin"]).first_operation, "infer")
        args = control.options(["bin", "--cuda", "--first-operation", "train"])
        with patch.object(control, "measure", return_value={}) as measure:
            control.observe({}, {}, args, False)
        self.assertEqual(
            [c.args[2] for c in measure.call_args_list], ["train", "infer"]
        )

    def test_isolation_is_explicit_and_recorded_for_independent_cuda(self):
        args = control.options(["bin", "--cuda", "--fresh-pairs"])
        self.assertTrue(args.isolate_workers)
        self.assertEqual(args.warmup_ms, 250)
        args = control.options(["bin", "--cuda", "--fresh-pairs", "--warmup-ms", "0"])
        self.assertEqual(args.warmup_ms, 0)
        args = control.options(["bin", "--cuda", "--gate"])
        self.assertTrue(args.isolate_workers)
        self.assertEqual(args.warmup_ms, 1000)
        args = control.options(["bin", "--cuda", "--gate", "--no-isolate-workers"])
        self.assertFalse(args.isolate_workers)
        self.assertTrue(args.fresh_pairs)
        args = control.options(["bin", "--isolate-workers"])
        self.assertTrue(args.fresh_pairs)

    def test_the_warmup_budget_counts_only_the_requested_operation(self):
        durations = [120000, 160000]
        record = Validation.record()
        initial = results.validate(
            record, Validation.problem, "train", len(record["times_ns"])
        )
        repeats = results.Repeats(record, initial)
        repeats.last_ns = 250000

        def reply(_, request):
            count = request["train"]
            updated = Validation.record()
            updated["values"][0][0] += 0.5
            updated["losses"][0] += 0.25
            return updated | {"times_ns": [durations.pop(0)] * count}

        with patch.object(control, "call", reply):
            # The initial estimate is high. Actual work, including the second request, must reach 1 ms before measurement can start.
            self.assertEqual(
                control.precondition(None, Validation.problem, "train", 1, repeats),
                {"calls": 9, "ns": 1280000},
            )
            self.assertEqual(
                control.precondition(None, Validation.problem, "train", 0, repeats),
                {"calls": 0, "ns": 0},
            )
        self.assertEqual(durations, [])
        self.assertEqual(repeats.value_delta, 0.5)
        self.assertEqual(repeats.loss_delta, 0.25)

    def test_precondition_is_reported_without_allocator_or_thread_diagnostics(self):
        args = control.options(["bin", "--fresh-pairs", "--warmup-ms", "1"])
        problem = Validation.problem | {"spec": {"steps": 3, "batch": 2}}

        def reply(_, request):
            return Validation.record() | {"times_ns": [500000] * request["train"]}

        with patch.object(control, "call", reply):
            result = control.measure(
                {"rust": None}, problem, "train", args, reverse=False
            )
        self.assertEqual(
            result["diagnostics"],
            {"conditions": {"rust": [{"calls": 2, "ns": 1000000}]}},
        )
        self.assertEqual(len(result["rust"]["blocks_ns"][0]), args.repeat)
        self.assertEqual(result["rust"]["warmup_ns"], [[500000] * args.warmup])

    def test_common_warmup_changes_neither_measured_order_nor_sample_count(self):
        problem = Validation.problem | {"spec": {"steps": 3, "batch": 2}}
        for source, peer in [("rust", "jax"), ("peer", "reference")]:
            common = ["bin", "--warmup-source", source, "--fresh-pairs"]
            for invalid in [
                ["--cuda"],
                ["--no-isolate-workers"],
                ["--cuda", "--no-isolate-workers", "--warmup-ms", "0"],
                ["--cuda", "--no-isolate-workers", "--gate"],
            ]:
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    control.options(common + invalid)
            args = control.options(
                common
                + [
                    "--cuda",
                    "--no-isolate-workers",
                    "--warmup-ms",
                    "1",
                    "--warmup",
                    "1",
                    "--repeat",
                    "3",
                ]
            )
            provider = "rust" if source == "rust" else peer
            self.assertEqual(
                control.measurement_settings(args)["timing_scope"],
                "shared_warmup_sensitivity",
            )
            workers = {"rust": "rust", peer: peer}
            for reverse in [False, True]:
                calls = []

                def reply(worker, request, calls=calls):
                    n = request["train"]
                    calls.append((worker, n))
                    return Validation.record() | {"times_ns": [500000] * n}

                with patch.object(control, "call", reply):
                    result = control.measure(
                        workers, problem, "train", args, reverse=reverse
                    )
                a, b = (peer, "rust") if reverse else ("rust", peer)
                self.assertEqual(
                    calls,
                    [
                        (b, 1),
                        (a, 1),
                        (provider, 2),
                        (a, 3),
                        (provider, 2),
                        (b, 3),
                    ],
                )
                for name in workers:
                    self.assertEqual(result[name]["blocks_ns"], [[500000] * 3])
                    self.assertEqual(
                        result["diagnostics"]["conditions"][name][0]["worker"], provider
                    )

    def test_training_precondition_separates_interleaved_calls_and_checks_repeats(self):
        base = ["bin", "--precondition-with-training"]
        for invalid in (
            ["--cuda", "--warmup-ms", "1"],
            ["--first-operation", "train", "--warmup-ms", "1"],
            ["--cuda", "--first-operation", "train", "--warmup-ms", "0"],
        ):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                control.options(base + invalid)
        args = control.options(
            base
            + [
                "--cuda",
                "--first-operation",
                "train",
                "--warmup-ms",
                "1",
                "--fresh-pairs",
                "--repeat",
                "5",
                "--warmup",
                "1",
            ]
        )
        problem = Validation.problem | {"spec": {"steps": 3, "batch": 2}}
        events = []

        def reply(_, request):
            ((op, n),) = request.items()
            events.append((op, n))
            record = Validation.record() | {"times_ns": [500000] * n}
            if op == "infer":
                record["losses"] = []
                record["values"][0][0] = 15.0
            elif ("infer", 1) in events:
                record["losses"][0] += 0.25
            return record

        with (
            patch.object(control, "call", reply),
            patch.object(control, "memory", return_value={}),
        ):
            result = control.observe({"rust": None}, problem, args, False)
            self.assertEqual(
                events,
                [
                    ("train", 1),
                    ("train", 2),
                    ("train", 5),
                    ("infer", 1),
                    ("train", 2),
                    ("infer", 5),
                ],
            )
            self.assertEqual(result["infer"]["rust"]["max_repeat_delta"], 0.0)
            self.assertEqual(result["train"]["rust"]["max_loss_repeat_delta"], 0.25)
            self.assertEqual(
                result["infer"]["diagnostics"]["conditions"]["rust"],
                [{"calls": 2, "ns": 1000000, "operation": "train"}],
            )
            self.assertEqual(len(result["infer"]["rust"]["blocks_ns"][0]), 5)
            events.clear()
            args.check_repeats = True
            with self.assertRaisesRegex(AssertionError, "unstable"):
                control.observe({"rust": None}, problem, args, False)

    def test_no_live_peer_and_score_only_after_timing_both_orders(self):
        args = control.options(
            [
                "bin",
                "--isolate-workers",
                "--blocks",
                "2",
                "--diagnostics",
                "--repeat",
                "3",
                "--infer-repeat",
                "31",
                "--check-trace",
            ]
        )
        spec = {"engine": "burn", "inference": "resident", "steps": 3, "batch": 2}
        replay = {
            "problem": Validation.problem | {"spec": spec},
            "setup_ns": 1,
            "weights": [0.1],
            "build": {},
            "host_head": [2, 3],
            "backend": "cpu",
            "model_transfer": False,
        }
        live, started, events = [], [], []
        args.clock = lambda: 1234

        @contextmanager
        def start(name, *_):
            self.assertEqual(live, [])
            live.append(name)
            started.append(name)
            yield name
            live.pop()

        def send(worker, message):
            self.assertEqual(live, [worker])
            if message == "memory":
                return {"pool": worker}
            if message == "verify":
                return {"online": [1.0], "target": [0.1]}
            if "problem" in message:
                self.assertEqual(worker, "jax")
                self.assertEqual(
                    message,
                    replay
                    | {
                        "jax_unroll": 1,
                        "jax_compact": False,
                        "jax_static": False,
                        "jax_powi": False,
                    },
                )
                return {"setup_ns": 2, "jax": "test", "backend": "cpu"}
            if "score" in message or "compare" in message:
                self.assertEqual(len(started), 5)
                self.assertEqual(events.count("memory"), 4)
                return (
                    {"start": 0.0, "mean": 0.0, "q_rmse": 1.0}
                    if "score" in message
                    else {"states": [], "mean_delta": 0.0, "residual": 0.0}
                )
            ((op, count),) = message.items()
            events.append(op)
            return Validation.record() | {
                "times_ns": [10 if worker == "rust" else 20] * count,
                "losses": [] if op == "infer" else [1.0, 0.8, 0.6],
            }

        def checkpoint(*_):
            self.assertEqual(events[-1], "train")
            events.append("memory")
            return {"peak_mib": 1.0, "gpu_resident_mib": None}

        with (
            patch.object(control, "command", start),
            patch.object(control, "read", return_value=replay),
            patch.object(control, "call", send),
            patch.object(control, "memory", checkpoint),
            patch.object(control, "scheduling", return_value={}),
        ):
            result = control.run(spec, args)

        self.assertEqual(live, [])
        self.assertEqual(started, ["rust", "jax", "jax", "rust", "rust"])
        self.assertEqual(result["weight_gap"], {"online": 0.0, "target": 0.0})
        for op in ("train", "infer"):
            for side in ("rust", "jax"):
                self.assertEqual(
                    [len(b) for b in result[op][side]["blocks_ns"]],
                    [31 if op == "infer" else 3] * 2,
                )
                self.assertEqual(
                    result[op][side]["warmup_ns"],
                    [[10 if side == "rust" else 20] * args.warmup] * 2,
                )
            self.assertEqual(result[op]["paired"]["median"]["median_ratio"], 0.5)
            self.assertEqual(result[op]["gap"]["max_abs_q"], 0.0)
            for profile in result[op]["diagnostics"]:
                for name in ("rust", "jax"):
                    self.assertEqual(
                        profile["conditions"][name],
                        [
                            {
                                "sm_mhz_before": 1234,
                                "sm_mhz_after": 1234,
                                "calls": 0,
                                "ns": 0,
                            }
                        ],
                    )
                self.assertEqual(profile["after"]["rust"], {"pool": "rust"})
                self.assertEqual(profile["before"]["jax"], {"pool": "jax"})
