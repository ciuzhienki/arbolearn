"""Control comparisons across independent workers and replay seeds."""

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control
import control_config
import control_results as results


class IndependentTrials(unittest.TestCase):
    def test_first_use_adds_compilation_and_setup_inside_each_pair(self):
        pairs = [self.pair(i) for i in range(3)]
        pairs[0]["setup_ns"]["rust"] = 100
        pairs[1]["train"]["rust"]["first_ns"] = 500
        self.assertEqual(
            results.ready_times(pairs[0], "reference", "train")["rust"], 130
        )
        joined = results.pool(pairs, "reference")
        self.assertEqual(
            results.ready_times(joined, "reference", "train"),
            {"rust": 130, "reference": 42},
        )
        self.assertEqual(results.ready_times(joined, "reference", "infer")["rust"], 44)
        sample = results.sampling_summary(joined, "train", "reference")["rust"]
        self.assertEqual(
            sample["worker_first_ns"],
            {"count": 3, "min": 30, "median": 32, "p95": 500, "max": 500},
        )
        self.assertEqual(sample["timed_block_ns"]["by_block"], [40, 42, 44])
        self.assertEqual(sample["block_first_ns"]["median"], 21)
        self.assertEqual(sample["block_first_over_rest"]["median"], 1.0)

    def test_sampling_keeps_persistent_blocks_separate_from_worker_startup(self):
        trial = self.pair(0)
        blocks = [[10, 1, 3], [5, 9, 11]]
        trial["infer"]["rust"]["blocks_ns"] = blocks
        trial["infer"]["reference"]["blocks_ns"] = [[9, 2, 1], [20, 1, 2]]
        stats = results.sampling_summary(trial, "infer", "reference")
        self.assertEqual(stats["rust"]["worker_first_ns"]["count"], 1)
        self.assertEqual(stats["rust"]["timed_block_ns"]["median"], 19.5)
        self.assertEqual(stats["rust"]["block_first_ns"]["p95"], 10)
        self.assertEqual(stats["rust"]["block_first_over_rest"]["median"], 2.75)
        self.assertEqual(stats["reference"]["timed_block_ns"]["by_block"], [12, 23])
        self.assertEqual(blocks, [[10, 1, 3], [5, 9, 11]])
        for name in ("rust", "reference"):
            trial["infer"][name]["blocks_ns"] = [[10], [5]]
        single = results.sampling_summary(trial, "infer", "reference")["rust"]
        self.assertEqual(single["timed_block_ns"]["by_block"], [10, 5])
        self.assertIsNone(single["block_first_over_rest"])

    def test_gate_resolution_depends_on_the_whole_family(self):
        plan = results.timing_gate_diagnostics(10, 12)
        self.assertEqual(plan["first_holm_threshold"], 0.05 / 12)
        self.assertEqual(plan["min_slower_at_first_step"], 10)
        self.assertEqual(plan["one_exception_p"], 11 / 1024)
        self.assertEqual(plan["pairs_for_one_exception_at_first_step"], 12)
        self.assertAlmostEqual(plan["first_step_power_example"]["power"], 0.9**10)
        # After eight stronger results, Holm can reject the same 9/10 tail.
        # The first-step diagnostic must never override this decision.
        tails = [1 / 1024] * 8 + [plan["one_exception_p"]] + [1.0] * 3
        family = {str(i): {"paired": {"median": {"p": p}}} for i, p in enumerate(tails)}
        self.assertIn("8/paired/median", control.apply_holm(family))
        self.assertEqual(family["8"]["paired"]["median"]["holm_p"], 4 * 11 / 1024)
        plan = results.timing_gate_diagnostics(12, 12)
        self.assertEqual(plan["min_slower_at_first_step"], 11)
        self.assertAlmostEqual(
            plan["first_step_power_example"]["power"], 0.9**12 + 12 * 0.9**11 * 0.1
        )
        self.assertEqual(
            results.timing_gate_diagnostics(10, 4)["min_slower_at_first_step"], 9
        )
        args = control.options(
            ["bin", "--task", "lake", "--gate", "--policy-gate", "--seed"]
            + list(map(str, range(12)))
        )
        self.assertEqual(control.gate_tests(args), 4 * 12 + 2)

    def test_endpoint_check_keeps_all_pairs_and_exit_status_precedence(self):
        def run(spec, args):
            pairs = [self.pair(i) for i in range(args.blocks)]
            for i, pair in enumerate(pairs):
                pair["spec"] = spec
                for op in ("infer", "train"):
                    case = pair[op]
                    case["unit"] = "states" if op == "infer" else "transitions"
                    slower = op == "train" and i < slow_pairs
                    case["rust"]["blocks_ns"] = [[11 if slower else 10] * args.repeat]
                    case["reference"]["blocks_ns"] = [[10] * args.repeat]
                    case["diagnostics"]["conditions"] = {
                        name: [{"sm_mhz_before": 500, "sm_mhz_after": 500}]
                        for name in ("rust", "reference")
                    }
                    if missing and i == 0:
                        del case["diagnostics"]["conditions"]["rust"][0][
                            "sm_mhz_before"
                        ]
            return results.pool(pairs, "reference")

        for slow_pairs, missing, status in [
            (9, False, 0),
            (10, False, 1),
            (10, True, 2),
        ]:
            with (
                self.subTest(status=status),
                tempfile.TemporaryDirectory() as folder,
                patch.object(control, "run", run),
                patch.object(
                    control, "sm_clock", return_value=contextlib.nullcontext()
                ),
                patch.object(control, "accelerator", return_value=None),
                patch.object(control, "configure", return_value={}),
                patch.object(control, "check_programs"),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                path = Path(folder) / "trial.json"
                args = [
                    "bin",
                    "--reference",
                    "other",
                    "--gate",
                    "--cuda",
                    "--blocks",
                    "10",
                ]
                args.extend(["--max-clock-spread", "0.05", "--json", str(path)])
                self.assertEqual(control.main(args), status)
                self.assertIn("does not establish equivalence", out.getvalue())
                report = json.loads(path.read_text())
                self.assertEqual(report["timing_scope"], "fresh_pairs")
                self.assertEqual(report["warmup_order"], "same_as_first_block")
                self.assertIsNone(report["jax_cpu_dispatch"])
                self.assertEqual(report["max_clock_spread"], 0.05)
                plan = report["timing_gate_diagnostics"]
                self.assertEqual(plan["tests"], 12)
                case = report["results"]["lake-double-41"]["train"]
                self.assertEqual(case["clocks"]["scope"], "endpoints_only")
                self.assertEqual(case["clocks"]["window"], "worker_request")
                self.assertEqual(case["clocks"]["matched"], 10 - int(missing))
                self.assertEqual(len(case["rust"]["blocks_ns"]), 10)
                self.assertEqual(
                    case["sampling"]["rust"]["timed_block_ns"]["count"], 10
                )
                expected = 11 / 1024 if slow_pairs == 9 else 1 / 1024
                self.assertEqual(case["paired"]["median"]["holm_p"], 12 * expected)
                self.assertEqual(
                    case["paired"]["median"]["regression"], slow_pairs == 10
                )

    @staticmethod
    def pair(i):
        def sample(train, value):
            return {
                "first_ns": 30 + i,
                "blocks_ns": [[value, value]],
                "quality": {"mean": 3.0, "start": 2.0, "q_rmse": 0.2},
                "max_repeat_delta": 0.0,
                "max_loss_repeat_delta": 0.0,
                "values": [[1.0], [2.0, 3.0 + i * 1e-7]],
                "losses": [2.0, 0.0, 1.0 + i * 1e-7] if train else [],
            }

        def measure(train):
            return {
                "rust": sample(train, 20 + i),
                "reference": sample(train, 40 + i),
                "gap": {"max_abs_q": 3 - i},
                "diagnostics": {"pair": i},
            }

        names = ("rust", "reference")
        return {
            "spec": {"steps": 3, "batch": 5, "task": "lake", "method": "dqn"},
            "host_head": [2, 3],
            "setup_ns": dict.fromkeys(names, 10 + i),
            "memory": {
                name: {"peak_mib": 2 + i, "gpu_resident_mib": None} for name in names
            },
            "weight_gap": {"target": 0.1 * i, "online": 0.0},
            "train": measure(True),
            "infer": measure(False),
            "replay_sha256": "one",
            "build": {"backend": "cpu"},
        }

    def test_order_can_break_periodicity_without_changing_the_replay_seed(self):
        for n in range(1, 40):
            order = control.pair_order(n, 37)
            self.assertEqual(order, control.pair_order(n, 37))
            self.assertEqual(len(order), n)
            self.assertFalse(order[0])
            self.assertEqual(sum(order), n // 2)
            self.assertEqual(sum(order[::2]), n // 4)
            for i in range(0, n - 1, 2):
                self.assertNotEqual(order[i], order[i + 1])
        args = control.options(
            ["bin", "--reference", "stable", "--order-seed", "0", "--blocks", "10"]
        )
        self.assertTrue(args.fresh_pairs)
        order = control.pair_order(args.blocks, args.order_seed)
        report = control.measurement_settings(args)
        self.assertEqual(report["order_seed"], 0)
        self.assertEqual(report["warmup_order"], "reverse_of_first_block")
        pairs = [self.pair(i) for i in range(10)]
        warmups = [[30 + i, 10 + i] for i in range(10)]
        for pair, initial in zip(pairs, warmups, strict=True):
            pair["train"]["rust"]["warmup_ns"] = [initial]
        with patch.object(control, "run_pair", side_effect=pairs) as run:
            result = control.run({}, args)
        self.assertEqual(result["train"]["rust"]["warmup_ns"], warmups)
        self.assertEqual([c.args[-1] for c in run.call_args_list], order)
        self.assertEqual(
            [x["first"] for x in result["starts"]],
            ["reference" if v else "rust" for v in order],
        )
        self.assertNotEqual(order, control.pair_order(10))

    def test_gate_measures_independent_pairs_and_preserves_ragged_actions(self):
        args = control.options(
            ["bin", "--reference", "stable", "--gate", "--blocks", "10"]
        )
        self.assertTrue(args.fresh_pairs)
        self.assertTrue(args.check_trace)
        self.assertTrue(args.check_repeats)
        self.assertTrue(
            control.options(
                [
                    "bin",
                    "--policy-gate",
                    "--seed",
                    "1",
                    "2",
                    "3",
                    "4",
                    "5",
                    "6",
                    "7",
                    "8",
                ]
            ).check_repeats
        )
        self.assertEqual(args.warmup, 3)
        with patch.object(
            control, "run_pair", side_effect=[self.pair(i) for i in range(10)]
        ) as run:
            result = control.run({}, args)
        self.assertEqual([c.args[-1] for c in run.call_args_list], [False, True] * 5)
        self.assertEqual(
            [x["first"] for x in result["starts"]], ["rust", "reference"] * 5
        )
        self.assertEqual(len(result["train"]["rust"]["blocks_ns"]), 10)
        self.assertEqual(len(result["train"]["diagnostics"]), 10)
        self.assertEqual(result["setup_ns"]["rust"], 14.5)
        self.assertEqual(result["train"]["reference"]["first_ns"], 34.5)
        self.assertEqual(
            result["memory"]["rust"], {"peak_mib": 11, "gpu_resident_mib": None}
        )
        self.assertAlmostEqual(result["weight_gap"]["target"], 0.9)
        self.assertEqual(result["infer"]["gap"]["max_abs_q"], 3)
        for operation, units in [("infer", 2), ("train", 15)]:
            candidate = result[operation]["rust"]
            self.assertAlmostEqual(candidate["max_repeat_delta"], 9e-7)
            self.assertAlmostEqual(
                candidate["max_loss_repeat_delta"],
                9e-7 if operation == "train" else 0.0,
            )
            self.assertEqual(candidate["per_second"], units * 1e9 / 24.5)
        args = control.options(["bin", "--reference", "stable"])
        self.assertFalse(args.fresh_pairs)
        with patch.object(control, "run_pair", return_value=self.pair(0)) as run:
            control.run({}, args)
        run.assert_called_once_with({}, args, "reference", False)

    def test_gate_rejects_common_drift_between_fresh_workers(self):
        for field in ("values", "losses"):
            other = self.pair(1)
            for name in ("rust", "reference"):
                data = other["train"][name][field]
                if field == "values":
                    data[1][0] += 0.02
                else:
                    data[1] += 0.02
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(AssertionError, "unstable"),
            ):
                results.pool([self.pair(0), other], "reference", check_repeats=True)
            # Diagnostic-only runs still report the size of the drift.
            sample = results.pool([self.pair(0), other], "reference")
            key = "max_repeat_delta" if field == "values" else "max_loss_repeat_delta"
            self.assertAlmostEqual(sample["train"]["rust"][key], 0.02)

    def test_equal_returns_preserve_each_workers_greedy_disagreements(self):
        # At CliffWalking state zero, up and left both stay put for -1.
        # Always going up gives -2 from every live state at gamma 0.5.
        pairs = [self.pair(0), self.pair(1)]
        problem = {"live": list(range(37)), "legal": [list(range(4))] * 37}
        ulp = 2**-23
        for i, pair in enumerate(pairs):
            pair["spec"].update(task="cliff", gamma=0.5)
            pair["host_head"] = [37, 4]
            for op in ("train", "infer"):
                row = pair[op]
                for name in ("rust", "reference"):
                    row[name]["quality"].update(mean=-2.0, start=-2.0)
                    row[name]["values"] = [[1.0, 0.0, 0.0, 1.0] for _ in range(37)]
                diff = {"mean_delta": 0.0, "residual": 0.0, "states": []}
                row["policy_difference"] = diff
                row["gap"]["max_abs_q"] = 0.0
                if i == 1 and op == "train":
                    row["rust"]["values"][0][3] += ulp
                    row["gap"]["max_abs_q"] = ulp
                    diff["states"].append(
                        {
                            "state": 0,
                            "old": 0,
                            "new": 3,
                            "visits": 3.75 / 37,
                            "contribution": 0.0,
                        }
                    )
                results.check_policy_difference(row, "reference", op)
                results.policy_margins(
                    diff, problem, row["reference"]["values"], row["rust"]["values"]
                )

        joined = results.pool(pairs, "reference", check_repeats=True)
        self.assertEqual(joined["train"]["policy_difference"]["states"], [])
        self.assertEqual(joined["train"]["policy_disagreement_pairs"], [1])
        self.assertEqual(joined["infer"]["policy_disagreement_pairs"], [])
        for start, pair in zip(joined["starts"], pairs, strict=True):
            self.assertEqual(
                start["policy_difference"],
                {op: pair[op]["policy_difference"] for op in ("train", "infer")},
            )
        change = joined["starts"][1]["policy_difference"]["train"]["states"][0]
        self.assertEqual(change["new_advantage"], ulp)
        self.assertEqual(change["old_advantage"], 0.0)
        self.assertEqual(joined["train"]["rust"]["max_repeat_delta"], ulp)

    def test_pool_rejects_different_inputs_changed_returns_and_extra_samples(self):
        for bad in ["replay_sha256", "build", "optional", "return", "blocks"]:
            other = self.pair(1)
            if bad == "optional":
                del other["weight_gap"]
            elif bad == "return":
                other["train"]["rust"]["quality"]["start"] = 1.0
            elif bad == "blocks":
                other["infer"]["reference"]["blocks_ns"].append([3, 3])
            else:
                other[bad] = "changed"
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                results.pool([self.pair(0), other], "reference")

    def test_pool_retains_each_mapping_and_all_timing_pairs(self):
        images = {"cublas": ["libcublas.so.13"]}
        stable = {"rust": images, "reference": {}}
        pairs = [self.pair(i) for i in range(4)]
        baseline = results.pool(pairs, "reference")
        self.assertNotIn("cuda_libs", baseline)
        self.assertNotIn("cuda_libs", baseline["starts"][0])
        for pair in pairs:
            pair["cuda_libs"] = stable.copy()
        same = results.pool(pairs, "reference")
        self.assertEqual(same["cuda_libs"], stable)
        self.assertNotIn("cuda_libs_diagnostics", same)
        pairs[1]["cuda_libs"]["rust"] = None
        pairs[2]["cuda_libs"]["rust"] = {"cublas": ["libcublas.so.13"] * 2}
        merged = results.pool(pairs, "reference")
        self.assertEqual(merged["cuda_libs"], {"reference": {}})
        self.assertEqual(
            merged["cuda_libs_diagnostics"],
            {"rust": {"missing_pairs": [1], "mapping_groups": [[0, 3], [2]]}},
        )
        self.assertEqual(
            [s["cuda_libs"] for s in merged["starts"]],
            [p["cuda_libs"] for p in pairs],
        )
        for op in ("train", "infer"):
            self.assertEqual(merged[op], baseline[op])
        del pairs[0]["cuda_libs"]
        partial = results.pool(pairs, "reference")
        self.assertNotIn("cuda_libs", partial["starts"][0])
        self.assertEqual(
            partial["cuda_libs_diagnostics"]["reference"],
            {"missing_pairs": [0], "mapping_groups": [[1, 2, 3]]},
        )
        pairs[1]["build"] = {"changed": True}
        with self.assertRaisesRegex(ValueError, "changed replay, model or build"):
            results.pool(pairs, "reference")

    def test_executable_replaced_after_first_pair(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "example"
            path.write_bytes(b"one")
            args = argparse.Namespace(program=path, reference=None)
            output = {
                "program_sha256": control_config.binary_id(path),
                "jax_worker_sha256": control_config.binary_id(
                    control_config.JAX_WORKER
                ),
            }
            with (
                patch.object(control_config, "JAX_WORKER", path),
                self.assertRaisesRegex(ValueError, "jax_worker executable changed"),
            ):
                control.check_programs(output, args)
            control.check_programs(output, args)
            path.write_bytes(b"two")
            with self.assertRaisesRegex(ValueError, "executable changed"):
                control.check_programs(output, args)

    def test_long_run_weights_measure_drift_and_reject_invalid_snapshots(self):
        expected = {"online": [1.0], "target": [2.0]}
        changed = {"online": [1.25], "target": [2.5]}
        self.assertEqual(
            control.compare_weights(expected, changed, 1, check=False),
            {"online": 0.25, "target": 0.5},
        )
        with self.assertRaises(AssertionError):
            control.compare_weights(expected, changed, 1)
        for invalid in ([], [float("nan")], [float("inf")], [1, 2]):
            with self.assertRaises(ValueError):
                control.compare_weights(
                    expected, changed | {"target": invalid}, 1, check=False
                )

    def test_policy_gate_only_counts_independent_seeds(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            control.options(
                [
                    "bin",
                    "--policy-gate",
                    "--blocks",
                    "100",
                    "--seed",
                    "1",
                    "2",
                    "3",
                    "4",
                    "5",
                    "6",
                ]
            )
        seeds = list(map(str, range(7)))
        args = control.options(
            ["bin", "--policy-gate", "--blocks", "1", "--seed", *seeds]
        )
        self.assertFalse(args.fresh_pairs)
        trials = {s: self.pair(i) for i, s in enumerate(seeds)}
        for record in trials.values():
            record["train"]["rust"]["quality"]["mean"] -= 1.0
        output = {"results": trials, "peer": "reference"}
        self.assertEqual(
            control.evaluate(output, args, {}), ["lake-dqn/return/paired/mean"]
        )
        self.assertEqual(output["policy"]["lake-dqn"]["seeds"], len(seeds))
        self.assertEqual(output["gates"], {"timing": False, "policy": True})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            control.options(["bin", "--gate", "--policy-gate", "--seed", *seeds])

    def test_combined_gates_correct_the_entire_family(self):
        trials = {i: self.pair(i) for i in range(6)}
        for record in trials.values():
            record["train"]["rust"]["quality"]["start"] -= 1.0
        output = {"results": trials, "peer": "reference"}
        observed = {"example": {"paired": {"median": {"p": 0.02}, "p95": {"p": 0.2}}}}
        # Each separate family could reject. With four tests the smallest
        # unadjusted tail of 1/64 exceeds 0.05/4.
        args = argparse.Namespace(gate=True, policy_gate=True)
        self.assertEqual(control.evaluate(output, args, observed), [])
        self.assertEqual(
            output["policy"]["lake-dqn"]["paired"]["start"]["holm_p"], 4 / 64
        )
