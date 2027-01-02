"""Export complete paired results without starting a benchmark worker."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_table


def report():
    trial = {
        "spec": {
            "task": "lake",
            "method": "double",
            "seed": 41,
            "steps": 1,
            "batch": 1,
            "hidden": 7,
            "engine": "burn",
            "boundary": "step",
            "inference": "resident",
        },
        "backend": "cpu",
        "host_head": [1, 2],
        "model_transfer": False,
        "build": {"checked_gradients": True},
        "jax": "1.0",
        "jax_unroll": 1,
        "jax_static": False,
        "jax_compact": True,
        "jax_powi": False,
        "jax_cpu_async": False,
        "replay_sha256": "a" * 64,
        "starts": [{} for _ in range(10)],
        "setup_ns": {"rust": 3_000_000, "jax": 4_000_000},
        "memory": {
            name: {"peak_mib": 3.5, "gpu_resident_mib": None}
            for name in ("rust", "jax")
        },
        "weight_gap": {"target": 0.0, "online": 1e-7},
    }
    calls = {"train": 20, "infer": 21}
    for op, repeat in calls.items():
        trial[op] = case = {
            "gap": {"max_abs_q": 0, "max_abs_loss": 0},
            "paired": {
                metric: {
                    "ratios": [2.0] * 10,
                    "median_ratio": 2.0,
                    "interval": [2, 2],
                    "holm_p": 0.00390625,
                    "regression": True,
                }
                for metric in ("median", "p95")
            },
        }
        for name, ns in (("rust", 2000), ("jax", 1000)):
            case[name] = {
                "blocks_ns": [[ns] * repeat for _ in range(10)],
                "median_us": ns / 1000,
                "p95_us": ns / 1000,
                "per_second": 1e9 / ns,
                "first_ns": ns,
                "max_repeat_delta": 0,
                "quality": {"mean": 0, "start": 0, "q_rmse": 0},
            }
    return {
        "workers": 1,
        "accelerator": None,
        "machine": "aarch64",
        "results": {"lake-double-41": trial},
        "peer": "jax",
        "program_sha256": "b" * 64,
        "jax_worker_sha256": "c" * 64,
        "gates": {"timing": True},
        "check_repeats": True,
        "pair_unit": "process",
        "isolated_workers": False,
        "warmup_ms": 10,
        "warmup": 3,
        "blocks": 10,
        "calls_per_block": calls,
        "first_operation": "train",
    }


class Export(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "run.json"
        self.data = report()
        self.trial = self.data["results"]["lake-double-41"]

    def export(self, *extra):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        self.out = io.StringIO()
        with redirect_stdout(self.out), redirect_stderr(io.StringIO()):
            control_table.main(
                ["--phase", "test phase", *map(str, (*extra, self.path))]
            )
        return list(csv.DictReader(io.StringIO(self.out.getvalue())))

    def reject(self, *extra):
        with self.assertRaises(SystemExit):
            self.export(*extra)
        self.assertEqual(self.out.getvalue(), "")

    def test_regression_and_both_operations_survive_export(self):
        train, infer = self.export()
        self.assertEqual(len(train), 73)
        self.assertEqual(train["trial"], "run")
        self.assertEqual(train["jax_controls"], "False")
        self.assertEqual(infer["jax_controls"], "")
        self.assertEqual(train["device"], "aarch64")
        self.assertEqual(train["median_holm_p"], "0.00390625")
        self.assertEqual(train["max_abs_weight"], "1e-07")
        self.assertEqual(train["compact"], "True")
        self.assertEqual(train["rust_setup_ms"], "3")
        self.assertEqual(infer["repeat"], "21")
        self.assertEqual(infer["p95_ratio"], "2")
        self.assertEqual(infer["boundary"], "")
        self.assertEqual(infer["max_abs_weight"], "")

    def test_optional_workload_check_uses_full_digests_and_complete_case_sets(self):
        flag = "--same-workloads"
        other = self.path.with_name("reference.json")
        self.trial["workload_sha256"] = "d" * 64
        self.reject(flag)
        other.write_text(json.dumps(self.data), encoding="utf-8")
        self.trial["spec"].update(engine="schedule", boundary="fit", inference="upload")
        self.trial["replay_sha256"] = "e" * 64
        self.assertEqual(len(self.export(flag, other)), 4)
        self.trial["spec"]["hidden"] += 1
        self.reject(flag, other)
        self.trial["spec"]["hidden"] -= 1
        self.trial["workload_sha256"] = "d" * 63 + "0"
        self.reject(flag, other)
        self.trial["workload_sha256"] = "d" * 64
        self.data["results"]["alias"] = self.trial
        self.reject(flag, other)
        self.data["results"]["alias"] = self.trial | {
            "spec": self.trial["spec"] | {"seed": 42}
        }
        self.reject(flag, other)
        del self.data["results"]["alias"]
        for digest in ("d" * 12, "z" * 64, None):
            self.trial["workload_sha256"] = digest
            other.write_text(json.dumps(self.data), encoding="utf-8")
            self.reject(flag, other)
        del self.trial["workload_sha256"]
        self.reject(flag, other)
        self.assertEqual(len(self.export(other)), 4)

    def test_device_needs_explicit_consistent_evidence(self):
        self.data.pop("machine")
        self.reject()
        self.data["accelerator"] = ["Example A, 1.2"]
        self.reject()
        self.trial["backend"] = "gpu"
        self.data["accelerator"] *= 2
        self.assertEqual(self.export()[0]["device"], "Example A")
        self.data["accelerator"].append("Example B, 1.2")
        self.reject()
        self.data["accelerator"] = None
        self.reject()
        self.trial.pop("backend")
        self.reject()

    def test_ungated_block_comparison_has_no_adjusted_probability(self):
        self.data.update(gates={"timing": False}, pair_unit="block")
        del self.trial["starts"]
        for op in ("train", "infer"):
            for metric in self.trial[op]["paired"].values():
                del metric["holm_p"]
                metric["interval"] = None
        for row in self.export():
            self.assertEqual(row["sample"], "block")
            self.assertEqual(row["p95_holm_p"], "")
            self.assertEqual(row["median_low"], "")
            self.assertEqual(row["median_ratio"], "2")
        peak = self.export("--memory")[0]
        self.assertEqual(peak["status"], "shared_process")
        self.assertEqual(peak["workers_per_side"], "1")
        self.assertEqual(peak["paired_ratio"], "")

    def test_incomplete_or_inconclusive_input_never_writes_a_partial_table(self):
        other = self.path.with_name("another.json")
        other.write_text(json.dumps(self.data), encoding="utf-8")
        self.assertEqual(len(self.export(other)), 4)
        duplicate = self.path.parent / "nested" / self.path.name
        duplicate.parent.mkdir()
        duplicate.write_text(json.dumps(self.data), encoding="utf-8")
        self.reject(duplicate)
        for key, value in (
            ("complete", False),
            ("timing_gate_status", "inconclusive"),
            ("timing_gate_diagnostics", {"tests": 8, "pairs": 10}),
            ("scheduler_mismatches", ["lake/train"]),
            ("clock_mismatches", ["lake/infer"]),
            ("cuda_libs_mismatches", ["lake/rust"]),
        ):
            with self.subTest(key=key):
                self.data[key] = value
                self.reject(other)
                del self.data[key]

    def test_missing_pairs_calls_and_ratios(self):
        case = self.trial["infer"]
        for samples in (
            self.trial["starts"],
            case["rust"]["blocks_ns"],
            case["jax"]["blocks_ns"][-1],
            case["paired"]["p95"]["ratios"],
        ):
            last = samples.pop()
            self.reject()
            samples.append(last)

    def test_raw_samples_decide_the_ratios_and_gate(self):
        case = self.trial["train"]
        metric = case["paired"]["median"]
        for data, key, replacement in (
            (case["rust"], "median_us", 1),
            (case["jax"], "p95_us", 3),
            (case["rust"], "per_second", 1.0),
            (case["rust"], "blocks_ns", [[500] * 20] * 10),
            (metric, "ratios", [2] * 9 + [1]),
            (metric, "median_ratio", 0.5),
            (metric, "interval", [0.5, 2]),
            (metric, "holm_p", 1),
            (metric, "regression", False),
        ):
            with self.subTest(key=key):
                original = data[key]
                data[key] = replacement
                self.reject()
                data[key] = original

    def test_legacy_summaries_preserve_absent_evidence(self):
        # This fixture has no raw worker outputs, trace flag or diagnostics.
        del self.trial["weight_gap"]
        train, _ = self.export()
        self.assertEqual(train["max_abs_weight"], "")
        self.assertEqual(train["clocks_matched"], "")
        self.data["check_trace"] = True
        self.reject()

    def test_memory_uses_aligned_workers_once_for_both_operations(self):
        for i, start in enumerate(self.trial["starts"]):
            start["memory"] = deepcopy(self.trial["memory"])
            start["memory"]["rust"]["peak_mib"] = 42 if i == 0 else 3.5
        self.trial["memory"]["rust"]["peak_mib"] = 42
        rows = self.export("--memory")
        self.assertEqual(len(rows), 4)
        peak = rows[0]
        self.assertEqual(peak["scope"], "worker_high_water")
        self.assertEqual(peak["paired_observed"], "10")
        self.assertEqual(peak["rust_max_mib"], "42")
        self.assertEqual(peak["peer_max_mib"], "3.5")
        self.assertEqual(peak["paired_ratio"], "1")
        self.assertEqual(peak["status"], "paired")
        self.assertEqual(len(self.export()[0]), 73)

    def test_memory_replays_raw_readings_before_any_export(self):
        for start in self.trial["starts"]:
            start["memory"] = deepcopy(self.trial["memory"])
        first = self.trial["starts"][0]["memory"]["rust"]
        for field, value in (
            ("peak_mib", 10),
            ("gpu_resident_mib", 1),
            ("resident_mib", False),
            ("anonymous_mib", -1),
            ("anon_huge_mib", float("nan")),
        ):
            first[field] = value
            self.reject()
            self.reject("--memory")
            first.pop(field)
        first["peak_mib"] = 3.5
        self.trial["memory"]["rust"]["peak_mib"] = 4
        self.reject()
        del first["peak_mib"]  # A discarded sample could explain the larger maximum.
        self.assertEqual(self.export("--memory")[0]["status"], "incomplete")
        self.trial["memory"]["rust"]["peak_mib"] = None
        self.reject()

    def test_nonoverlapping_gpu_samples_cannot_support_a_ratio(self):
        self.data["accelerator"] = ["Example A, 1.2"]
        self.trial["backend"] = "gpu"
        for side in self.trial["memory"].values():
            side["gpu_resident_mib"] = 128
        for i, start in enumerate(self.trial["starts"]):
            start["memory"] = deepcopy(self.trial["memory"])
            start["memory"]["jax" if i % 2 else "rust"]["gpu_resident_mib"] = None
        gpu = self.export("--memory")[-1]
        self.assertEqual(gpu["scope"], "after_both")
        self.assertEqual((gpu["rust_observed"], gpu["peer_observed"]), ("5", "5"))
        self.assertEqual(gpu["paired_observed"], "0")
        self.assertEqual(gpu["paired_ratio"], "")
        self.assertEqual(gpu["status"], "incomplete")

    def test_missing_and_zero_counters_retain_distinct_meanings(self):
        peak, resident, *_ = self.export("--memory")
        self.assertEqual(peak["status"], "summary_only")
        self.assertEqual(peak["paired_observed"], "")
        self.assertEqual(resident["status"], "unrecorded")
        for side in self.trial["memory"].values():
            side.update(peak_mib=None, resident_mib=4, anon_huge_mib=0)
        for start in self.trial["starts"]:
            start["memory"] = self.trial["memory"]
        peak, resident, _, huge = self.export("--memory")
        self.assertEqual(self.export()[0]["rust_rss_mib"], "")
        self.assertEqual((peak["rust_max_mib"], peak["paired_observed"]), ("", "0"))
        self.assertEqual(resident["paired_ratio"], "1")
        del self.trial["memory"]["rust"]["resident_mib"]
        partial = self.export("--memory")[1]
        self.assertEqual(partial["rust_observed"], "")
        self.assertEqual(partial["peer_observed"], "10")
        self.assertEqual(partial["paired_observed"], "")
        self.assertEqual(
            (huge["status"], huge["rust_max_mib"], huge["paired_ratio"]),
            ("zero", "0", ""),
        )

    def test_retained_outputs_bound_gaps_and_must_agree_on_shape(self):
        self.data["check_trace"] = True
        train = self.trial["train"]
        infer = self.trial["infer"]
        for side in ("rust", "jax"):
            train[side].update(values=[[1.0, 0.5]], losses=[0.25])
            infer[side].update(values=[[0.0, -1.0]], losses=[])
        # A different block may have produced the largest difference.
        train["gap"]["max_abs_loss"] = 1e-7
        self.assertEqual(self.export()[0]["max_abs_loss"], "1e-07")
        for row, key, invalid in (
            (train["rust"], "losses", []),
            (train["jax"], "losses", [0.25 + 1e-6]),
            (train["rust"], "losses", [False]),
            (train["rust"], "max_repeat_delta", -1),
            (train["jax"]["quality"], "q_rmse", -1),
            (infer["jax"], "values", []),
            (infer["rust"], "values", [[1.0]]),
            (infer["rust"], "values", [[float("nan"), 0]]),
            (infer["jax"], "values", [[0.0, -1.0 + 1e-7]]),
            (infer["rust"], "losses", [0.25]),
            (self.trial, "weight_gap", {"online": 0.0}),
            (self.trial["memory"]["rust"], "peak_mib", -3),
        ):
            with self.subTest(key=key, invalid=invalid):
                original = row[key]
                row[key] = invalid
                self.reject()
                row[key] = original
        del train["jax"]["losses"]
        self.reject()

    def test_long_policy_run_can_drift_but_still_checks_early_updates(self):
        self.data["gates"]["timing"] = False
        self.data["check_trace"] = False
        self.trial["spec"]["steps"] = 3
        train = self.trial["train"]
        for name, value in (("rust", 1.0), ("jax", 0.0)):
            train[name].update(values=[[value]], losses=[0.0, 0.0, value])
            train[name]["per_second"] *= 3
        train["gap"].update(max_abs_loss=1.0, max_abs_q=1.0)
        self.assertEqual(self.export()[0]["max_abs_loss"], "1")
        self.data["check_trace"] = True
        self.reject()
        self.data["check_trace"] = False
        train["jax"]["losses"][1] = 0.9
        self.reject()

    def test_limits_are_rechecked_against_raw_pair_diagnostics(self):
        self.data.update(max_clock_spread=0.05, max_runnable_share=0.3)
        for op in ("train", "infer"):
            case = self.trial[op]
            case["clocks"] = {"limit": 0.05, "matched": 10, "missing": 0}
            case["scheduler"] = {"limit": 0.3, "valid": True}
            case["diagnostics"] = [
                {
                    "conditions": {
                        side: [{"sm_mhz_before": 600, "sm_mhz_after": 600}]
                        for side in ("rust", "jax")
                    },
                    "blocks": {
                        side: [[{"cpu_ms": 8, "runnable_ms": 2}]]
                        for side in ("rust", "jax")
                    },
                }
                for _ in range(10)
            ]
        self.assertEqual(self.export()[0]["clocks_matched"], "10")
        pair = self.trial["train"]["diagnostics"][0]
        pair["conditions"]["rust"][0]["sm_mhz_after"] = 30
        self.reject()
        pair["conditions"]["rust"][0]["sm_mhz_after"] = 600
        pair["blocks"]["jax"][0][0]["runnable_ms"] = 4
        self.reject()

    def test_compact_conditions_cannot_hide_a_recorded_limit_violation(self):
        self.data.update(max_clock_spread=0.05, max_runnable_share=0.3)
        for op in ("train", "infer"):
            self.trial[op].update(
                clocks={"matched": 10, "missing": 0, "relative_spread": [0.05] * 10},
                scheduler={"valid": True, "rust": {"share": [0.3] * 10}},
            )
        self.assertEqual(self.export()[0]["clocks_matched"], "10")
        self.trial["infer"]["clocks"]["relative_spread"][0] = 0.06
        self.reject()
        self.trial["infer"]["clocks"]["relative_spread"][0] = 0.05
        self.trial["train"]["scheduler"]["rust"]["share"][0] = 0.31
        self.reject()

    def test_policy_only_recomputes_both_sign_tests_over_distinct_seeds(self):
        self.data["gates"] = {"timing": False, "policy": True}
        trials = {}
        for seed in range(6):
            t = deepcopy(self.trial)
            t["spec"]["seed"] = seed
            t["train"]["rust"]["quality"].update(mean=-1, start=-1)
            trials[str(seed)] = t
        self.data["results"] = trials
        self.data["policy"] = {}
        self.reject()
        # Six slower returns out of six give p = 1/64 for both objectives.
        # The timing ratios in the report must not count in this family.
        signs = {
            name: {
                "worse": 6,
                "better": 0,
                "p": 1 / 64,
                "holm_p": 2 / 64,
                "regression": True,
            }
            for name in ("mean", "start")
        }
        group = {"seeds": 6, "paired": signs}
        self.data["policy"]["lake-double"] = group
        rows = self.export()
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[0]["mean_delta"], "-1")
        self.assertEqual(rows[0]["median_holm_p"], "")
        for row, key, bad in (
            (group, "seeds", 5),
            (signs, "mean", {}),
            (signs["mean"], "worse", 0),
            (signs["start"], "regression", False),
            (signs["start"], "holm_p", 1 / 64),
            (trials["1"]["spec"], "seed", 0),
        ):
            with self.subTest(key=key):
                initial = row[key]
                row[key] = bad
                self.reject()
                row[key] = initial

    def test_pooled_tail_counts_must_match_timings(self):
        values = self.trial["train"]["rust"]
        tail = {
            "cutoff_ns": 2000,
            "equal_by_block": [20] * 10,
            "above_by_block": [0] * 10,
        }
        values["pooled_p95"] = tail
        self.export()
        tail["above_by_block"][0] = 1
        self.reject()

    def test_policy_tests_share_the_timing_family(self):
        self.data["gates"]["policy"] = True
        self.data["policy"] = {"lake-double": {"seeds": 1}}
        self.reject()
        # Four timing tests plus two policy tests at one seed. All four
        # timing metrics show ten losses, giving the same adjusted tail.
        for op in ("train", "infer"):
            for metric in self.trial[op]["paired"].values():
                metric["holm_p"] = 6 / 1024
        train, infer = self.export()
        self.assertEqual(train["median_holm_p"], "0.005859375")
        self.assertEqual(infer["p95_holm_p"], "0.005859375")


if __name__ == "__main__":
    unittest.main()
