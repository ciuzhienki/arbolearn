"""Check the compact Student tables without the private Nsight captures."""

import csv
import hashlib
import json
import unittest
from collections import Counter
from decimal import Decimal
from statistics import median

import export
import fingerprints

BUILDS = {
    "std58": 5,
    "tune59": 2,
    "head61": 2,
    "dnn68": 2,
    "stable61": 2,
    "packed70": 2,
    "ranked73": 4,
    "matched80": 8,
    "shared84": 4,
    "heads91": 5,
}


def rows(name):
    with (export.HERE / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def key(row):
    return tuple(row[k] for k in ("label", "steps", "group_steps", "arm", "trace"))


class Archive(unittest.TestCase):
    def test_record_identity(self):
        records = {r["steps"]: r for r in rows("records")}
        self.assertEqual(records.keys(), {"2", "12", "18", "32"})
        for p in rows("pairs"):
            self.assertEqual(p["record_sha256"], records[p["steps"]]["record_sha256"])

    def test_hashes_remove_only_expected_fields(self):
        def encode(fields):
            return json.dumps(fields, separators=(",", ":"), sort_keys=True).encode()

        inputs = {"blocks": 2, "weights": [-0.25, 1e-8], "width": 13}
        outputs = inputs | {
            "first": [1],
            "final": [2],
            "losses": [4, 3],
            "repeat_weights_max_spread": 0.0,
        }
        record = outputs | {"preparation_ms": 0.1, "ms": [1.2, 1.3]}
        hashes = tuple(
            hashlib.sha256(encode(row)).hexdigest() for row in (record, outputs, inputs)
        )
        self.assertEqual(fingerprints.hashes(encode(record)), hashes)
        with self.assertRaisesRegex(ValueError, "compact"):
            fingerprints.hashes(encode(outputs))

    def test_node_accounting_and_graph_envelopes(self):
        profiles = {key(row): row for row in rows("profiles")}
        copies = {key(row): row for row in rows("transfers")}
        kernels = rows("kernels")
        self.assertEqual(profiles.keys(), copies.keys())
        self.assertEqual(
            {key(k) for k in kernels}, {k for k in profiles if k[-1] == "node"}
        )
        for case, p in profiles.items():
            count = int(p["fits"])
            updates = count * int(p["steps"])
            self.assertEqual(int(copies[case]["dtoh_bytes"]), 4 * updates)
            if p["trace"] == "graph":
                self.assertEqual(p["graph_intervals"], p["api_graph_launch"])
                self.assertFalse(p["busy_ms"] or p["idle_ms"] or p["kernels"])
                continue
            self.assertEqual(
                int(p["graph_kernels"]) + int(p["outside_kernels"]), int(p["kernels"])
            )
            detail = [row for row in kernels if key(row) == case]
            self.assertEqual(sum(int(k["calls"]) for k in detail), int(p["kernels"]))
            self.assertEqual(
                sum(Decimal(k["total_ms"]) for k in detail), Decimal(p["kernel_ms"])
            )
            self.assertEqual(
                Decimal(p["busy_ms"]) + Decimal(p["idle_ms"]), Decimal(p["span_ms"])
            )
            for k in detail:
                self.assertEqual(export.family(k["top_symbol"]), k["family"])
                self.assertAlmostEqual(
                    float(k["total_ms"]) / count,
                    float(k["ms_per_fit"]),
                    delta=0.00000051,
                )

    def test_launch_and_copy_counts(self):
        profiles = [p for p in rows("profiles") if p["label"] in BUILDS]
        self.assertEqual(Counter(p["label"] for p in profiles), BUILDS)
        copies = {key(row): row for row in rows("transfers")}
        for p in profiles:
            groups = {"2": 2, "12": 4, "18": 6, "32": 4}[p["steps"]]
            self.assertEqual((p["fits"], p["groups_per_fit"]), ("3", str(groups)))
            extra = p["label"] == "packed70" and p["steps"] == "12"
            self.assertEqual(p["api_context_sync"], "2" if extra else "1")
            transfer = copies[key(p)]
            self.assertEqual(
                (transfer["htod_bytes"], transfer["dtoh_calls"]), ("0", str(3 * groups))
            )
            if p["arm"] == "rust":
                self.assertEqual(
                    (p["api_graph_launch"], p["api_event_sync"]), (str(3 * groups), "6")
                )
                self.assertEqual(p["api_kernel_launch"], p["refresh_kernels"])
                if p["trace"] == "node":
                    self.assertEqual(p["outside_kernels"], p["refresh_kernels"])
            else:
                self.assertGreater(
                    int(p["api_kernel_launch"]), int(p["outside_kernels"])
                )
                self.assertEqual(p["api_sync"], "1")

    def test_per_fit_table(self):
        doc = (export.HERE / "README.md").read_text(encoding="utf-8").splitlines()
        kernels = rows("kernels")
        for p in rows("profiles"):
            build, steps = p["label"], p["steps"]
            if build not in BUILDS or p["trace"] != "node":
                continue
            t = Counter(
                {
                    k["family"]: Decimal(k["total_ms"]) / 3
                    for k in kernels
                    if key(k) == key(p)
                }
            )
            total = sum(t.values())
            explicit = (
                t["implicit_conv"],
                t["wgrad_alg0"] + t["wgrad_alg1"] + t["wgrad_grouped"],
            )
            winograd = sum(v for name, v in t.items() if name.startswith("winograd"))
            if p["arm"] == "jax":
                parts = (*explicit, winograd, t["matrix"])
            elif build in ("ranked73", "matched80", "shared84", "heads91"):
                parts = (*explicit, t["dgrad"], winograd, t["matrix"])
            elif build in ("dnn68", "packed70"):
                parts = (
                    *explicit,
                    t["dgrad"],
                    t["scudnn_split_k"],
                    t["direct_conv"] + t["conv_transpose"],
                )
            else:
                parts = (
                    t["direct_conv"],
                    t["conv_transpose"],
                    t["matrix"],
                    t["copy"] + t["slice"],
                )
            values = " | ".join(
                f"{ms:.2f}" for ms in (*parts, total - sum(parts), total)
            )
            self.assertIn(f"| `{build}` | {steps} | {values} |", doc)

    def test_activation_table(self):
        doc = (export.HERE / "README.md").read_text(encoding="utf-8").splitlines()
        rust = {
            (p["label"], p["steps"]): p for p in rows("profiles") if p["arm"] == "rust"
        }
        for steps in ("2", "12", "18", "32"):
            a, b = rust["matched80", steps], rust["shared84", steps]
            for k in ("api_graph_launch", "outside_kernels", "api_sync"):
                self.assertEqual(a[k], b[k])
            (act,) = [
                r
                for r in rows("kernels")
                if key(r) == key(b) and r["family"] == "activation"
            ]
            x, y = (Decimal(r["kernel_ms"]) / 3 for r in (a, b))
            self.assertIn(
                f"| {steps} | {int(a['kernels']):,} | {int(b['kernels']):,} | "
                f"{act['calls']} | {x:.3f} | {y:.3f} | {x - y:.3f} |",
                doc,
            )

    def test_cudnn_names_and_helper_counts(self):
        cases = {
            (r["label"], r["steps"], r["family"]): int(r["calls"])
            for r in rows("kernels")
            if r["label"] in ("dnn68", "packed70", "stable61")
        }
        self.assertEqual(cases["dnn68", "32", "wgrad_alg1"], 384)
        self.assertEqual(cases["packed70", "12", "wgrad_alg1"], 108)
        self.assertEqual(cases["packed70", "32", "wgrad_grouped"], 96)
        self.assertEqual(cases["packed70", "32", "wgrad_offsets"], 768)
        self.assertEqual(cases["packed70", "32", "scudnn_split_k"], 384)
        self.assertEqual(cases["packed70", "32", "dgrad"], 384)
        self.assertEqual(cases["stable61", "32", "winograd_wgrad"], 1440)
        self.assertNotIn(("stable61", "32", "wgrad_grouped"), cases)

    def test_packed_runs(self):
        packed = {p["steps"]: p for p in rows("pairs") if p["label"] == "packed70"}
        expected = {"2": (32, 11), "12": (64, 34), "18": (64, 41), "32": (64, 34)}
        for steps, (held, optimal) in expected.items():
            row = packed[steps]
            self.assertEqual(row["separate_values"], str(steps in ("12", "32")))
            self.assertEqual(row["clock_interval_ns"], "10000000")
            self.assertEqual(row["clock_matched"], "False")
            self.assertEqual(int(row["holdout"]), held)
            self.assertEqual(row["max_disagreements"], "0")
            for arm in ("rust", "jax"):
                self.assertEqual(int(row[f"{arm}_min_optimal"]), optimal)
        self.assertEqual(packed["32"]["covered_pairs"], "0")
        self.assertEqual(packed["18"]["augmentation"], "d4-balanced")
        detail = [b for b in rows("blocks") if b["label"] == "packed70"]
        self.assertEqual(
            Counter(b["clock_check"] for b in detail),
            {"uncovered": 7, "over_5pct": 3, "within_5pct": 6},
        )
        for b in detail:
            if b["steps"] == "2" and b["clock_spread"]:
                self.assertEqual((b["rust_min_mhz"], b["jax_min_mhz"]), ("1590", "585"))
                self.assertLessEqual(int(b["jax_max_mhz"]), 645)
            if b["steps"] == "32":
                self.assertGreater(int(b["jax_max_gap_ns"]), 70_000_000)

    def test_baseline_clock_failures(self):
        pairs = {p["steps"]: p for p in rows("pairs") if p["label"] == "std58"}
        self.assertEqual(pairs["12"]["jax_missed_pairs"], "3")
        self.assertEqual(pairs["32"]["rust_missed_pairs"], "2")
        self.assertEqual(pairs["32"]["within_5pct"], "0")
        for pair in pairs.values():
            self.assertEqual(pair["clock_matched"], "False")
            self.assertEqual((pair["holdout"], pair["max_disagreements"]), ("64", "0"))
            self.assertEqual(
                (pair["rust_min_optimal"], pair["jax_min_optimal"]), ("34", "34")
            )

    def test_ranked_builds_used_the_same_schedule(self):
        runs = {(r["label"], r["steps"]): r for r in rows("pairs")}
        layout = ("record_sha256", "steps", "group_steps", "repeats", "pairs")
        timing = ("first_arms", "seed", "warmup_ms", "clock_interval_ns")
        scores = ("holdout", "max_disagreements", "rust_min_optimal", "jax_min_optimal")
        commands = (export.HERE / "reproduce.md").read_text(encoding="utf-8")
        for steps in ("2", "12", "18", "32"):
            original = runs["packed70", steps]
            self.assertEqual(runs["ranked73", steps]["clock_matched"], "False")
            for label in ("ranked73", "matched80", "shared84"):
                candidate = runs[label, steps]
                self.assertNotEqual(
                    original["program_sha256"], candidate["program_sha256"]
                )
                self.assertIn(candidate["program_sha256"], commands)
                for field in layout + timing + scores:
                    self.assertEqual(original[field], candidate[field], field)
            a, b = runs["matched80", steps], runs["shared84", steps]
            for k in ("rust", "jax"):
                for values in ("losses", "final"):
                    digest = f"{k}_{values}_sha256"
                    self.assertEqual(a[digest], b[digest])
        detail = [b for b in rows("blocks") if b["label"] == "ranked73"]
        self.assertEqual(
            Counter(b["clock_check"] for b in detail),
            {"uncovered": 4, "over_5pct": 7, "within_5pct": 5},
        )

    def test_timing_and_drift_tables(self):
        doc = (export.HERE / "README.md").read_text(encoding="utf-8").splitlines()
        for r in rows("pairs"):
            start = f"| `{r['label']}` | {r['steps']} | "
            gaps = int(r["pairs"]) - int(r["covered_pairs"])
            drift = int(r["covered_pairs"]) - int(r["within_5pct"])
            medians = " | ".join(
                f"{float(r[name + '_median_ms']):.3f}" for name in ("rust", "jax")
            )
            self.assertIn(
                start
                + f"{r['pairs']} | {r['repeats']} | {medians} | {gaps} | {drift} |",
                doc,
            )
            keys = (
                "jax_repeat_loss_max_spread",
                "jax_last_fit_loss_range",
                "first_max_abs",
                "losses_max_abs",
                "final_max_abs",
            )
            self.assertIn(
                start + " | ".join(f"{float(r[key]):.4g}" for key in keys) + " |", doc
            )

    def test_file_evidence_and_paired_ratios(self):
        doc = (export.HERE / "README.md").read_text(encoding="utf-8").splitlines()
        blocks = rows("blocks")
        for run in rows("pairs"):
            tag, steps = run["label"], run["steps"]
            items = [b for b in blocks if (b["label"], b["steps"]) == (tag, steps)]
            if tag not in ("matched80", "shared84", "heads91"):
                self.assertFalse(any(r["files_matched"] for r in [run, *items]))
                continue
            self.assertTrue(all(r["files_matched"] == "True" for r in [run, *items]))
            for b in items:
                names = set(b["cuda_shared"].split("|"))
                self.assertTrue({"cuda", "cublas", "cublasLt", "cudnn"} <= names)
                self.assertFalse(b["cuda_different"] or b["cuda_duplicates"])
            for metric in ("median_ratio", "p95_ratio"):
                self.assertEqual(
                    float(run[metric]), median(float(b[metric]) for b in items)
                )
            for arm in ("rust", "jax"):
                for field in ("losses", "final"):
                    self.assertRegex(run[f"{arm}_{field}_sha256"], "^[a-f0-9]{64}$")
            passed = all(b["clock_check"] == "within_5pct" for b in items)
            self.assertEqual(run["clock_matched"], str(passed))
            if passed:
                ratios = [float(b["median_ratio"]) for b in items]
                self.assertIn(
                    f"| `{tag}` | {steps} | {float(run['rust_p95_ms']):.3f} | "
                    f"{float(run['jax_p95_ms']):.3f} | {min(ratios):.3f} to {max(ratios):.3f} | "
                    f"{median(ratios):.3f} | {float(run['p95_ratio']):.3f} |",
                    doc,
                )

    def test_optional_program_settings(self):
        flag = "deterministic_ops_requested"
        old = {"program_sha256": "a" * 64}
        run = old | {flag: True}
        self.assertEqual(export.program_settings(old, [{}]), {})
        self.assertEqual(export.program_settings(run, [run]), {flag: True})
        for p in ({}, run | {flag: False}, run | {"program_sha256": "b" * 64}):
            with self.assertRaisesRegex(ValueError, "executable"):
                export.program_settings(run, [run, p])

    def test_invalid_file_evidence_and_loss_digests(self):
        self.assertEqual(export.file_check({}), {})
        memory = {"cuda": {"cuda": ["libcuda.so"]}}
        pair = {"arms": {k: {"memory": memory} for k in ("rust", "jax")}}
        audit = {
            "shared": ["cuda"],
            "different": ["cuda"],
            "duplicates": [],
            "matched": False,
        }
        pair["cuda_files"] = audit
        self.assertFalse(export.file_check(pair)["files_matched"])
        audit["matched"] = True
        with self.assertRaisesRegex(ValueError, "file check"):
            export.file_check(pair)
        audit.update(shared=["cuda", "cudnn"], different=[])
        with self.assertRaisesRegex(ValueError, "mappings"):
            export.file_check(pair)
        audit.update(shared=["cuda"], duplicates=["cuda"], matched=False)
        memory["cuda"]["cuda"].append("libcuda.so")
        self.assertFalse(export.file_check(pair)["files_matched"])
        audit.update(duplicates=[], matched=True)
        with self.assertRaisesRegex(ValueError, "mappings"):
            export.file_check(pair)
        with self.assertRaisesRegex(ValueError, "loss digest"):
            export.fingerprints([{"losses": [1.0], "f32_sha256": {}}])

    def test_timing_and_repetitions(self):
        runs = {(r["label"], r["steps"]): r for r in rows("pairs")}
        standard, stable = runs["head61", "32"], runs["stable61", "32"]
        self.assertEqual(
            standard["clock_issue_counts"],
            "clock_drift=1|jax.long_gap=2|rust.long_gap=2",
        )
        self.assertEqual(stable["clock_issue_counts"], "clock_drift=2|rust.long_gap=2")
        for field in (
            "program_sha256",
            "record_sha256",
            "first_arms",
            "seed",
            "repeats",
        ):
            self.assertEqual(standard[field], stable[field])
        for field in ("repeat_loss_max_spread", "last_fit_loss_range"):
            self.assertGreater(float(standard["jax_" + field]), 0)
            self.assertEqual(float(stable["jax_" + field]), 0)
            self.assertEqual(float(standard["rust_" + field]), 0)
        blocks = rows("blocks")
        counts = Counter(
            b["clock_check"]
            for b in blocks
            if b["label"] in {"std58", "head61", "stable61"}
        )
        self.assertEqual(counts, {"uncovered": 8, "over_5pct": 4, "within_5pct": 6})
        for b in blocks:
            if b["label"] == "stable61":
                self.assertEqual(b["max_loss_step"], "27")
                self.assertGreater(float(b["losses_max_abs"]), 0.002)
        for case, run in runs.items():
            items = [b for b in blocks if (b["label"], b["steps"]) == case]
            self.assertEqual(len(items), int(run["pairs"]))
            order = export.worker_order(int(run["seed"]), len(items))
            self.assertEqual([b["first_arm"] for b in items], [o[0] for o in order])
            self.assertEqual(
                sum(not b["rust_issues"] and not b["jax_issues"] for b in items),
                int(run["covered_pairs"]),
            )
            for field in (
                "rust_repeat_loss_max_spread",
                "jax_repeat_loss_max_spread",
                "first_max_abs",
                "losses_max_abs",
                "final_max_abs",
            ):
                self.assertEqual(max(float(b[field]) for b in items), float(run[field]))

    def test_ambiguous_kernel_names(self):
        self.assertEqual(export.family("implicit_convolve_sgemm"), "implicit_conv")
        self.assertEqual(
            export.family("conv_transpose2d_direct_nhwc"), "conv_transpose"
        )
        self.assertEqual(export.family("input_transpose_fusion"), "transpose")
        self.assertEqual(export.family("volta_sgemm_128x32_nt"), "matrix")
        self.assertEqual(export.family("internal::gemvx::kernel"), "matrix")
        self.assertEqual(export.family("splitKreduce_kernel"), "split_k")
        self.assertEqual(export.family("slice_assign_kernel_e_f32"), "slice")
        self.assertEqual(export.family("col2im_kernel_e_f32"), "col2im")
        self.assertEqual(export.family("kernel"), "other")

    def test_bad_denominator_or_incomplete_symbol_time(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            export.profile({}, "rust", 12, 5, "node", 3)
        report = {"kernel_breakdown": {}, "kernels": {"total_ms": 1}}
        with self.assertRaisesRegex(ValueError, "kernel time"):
            list(export.kernels(report, 3))


def observed(times):
    data = {"start_unix_ns": 5_000_000, "end_unix_ns": 45_000_000}
    samples = [
        {
            "sm_mhz": 1590,
            "start_unix_ns": t,
            "end_unix_ns": t,
            "start_monotonic_ns": [t, t],
            "end_monotonic_ns": [t, t],
        }
        for t in times
    ]
    window = export.student.clock_window(samples, data)
    return data | {
        "clocks": window,
        "clock_sampling": export.student.clock_sampling(window),
    }


class Sampling(unittest.TestCase):
    def test_same_coverage_for_both_intervals(self):
        rule = {"min_inside": 2, "max_gap_ns": 30_000_000, "max_spread": 0.05}
        for period, extra in ((15_000_000, {}), (10_000_000, {"clock_rule": rule})):
            ns = export.interval({"clock_interval_ns": period, **extra})
            arm = observed([1, 10_000_000, 40_000_000, 50_000_000])
            self.assertTrue(arm["clocks"]["covered"])
            self.assertEqual(export.check_clock(arm, ns)["max_interval_ns"], 30_000_000)
        with self.assertRaisesRegex(ValueError, "rule"):
            export.interval(
                {
                    "clock_interval_ns": 10_000_000,
                    "clock_rule": rule | {"max_gap_ns": 20_000_000},
                }
            )
        with self.assertRaisesRegex(ValueError, "interval"):
            export.interval({"clock_interval_ns": 20_000_000})

    def test_replay_failed_windows(self):
        for times, issue in (
            ([1, 10_000_000, 40_000_001, 50_000_000], "long_gap"),
            ([1, 25_000_000, 50_000_000], "too_few_inside"),
            ([], "no_samples"),
        ):
            arm = observed(times)
            clock = arm["clocks"]
            self.assertEqual(clock["issues"], [issue])
            self.assertEqual(export.check_clock(arm, 10_000_000), arm["clock_sampling"])
            clock.pop("samples")
            with self.assertRaisesRegex(ValueError, "missing clock samples"):
                export.check_clock(arm, 10_000_000)
            self.assertEqual(export.check_clock(arm, 15_000_000), {})

    def test_corrupt_gap_or_polling_metadata(self):
        arm = observed([1, 10_000_000, 40_000_001, 50_000_000])
        arm["clock_sampling"]["max_read_ns"] = 5
        with self.assertRaisesRegex(ValueError, "sampling"):
            export.check_clock(arm, 10_000_000)
        arm["clocks"]["max_gap_ns"] = 0
        with self.assertRaisesRegex(ValueError, "coverage"):
            export.check_clock(arm, 10_000_000)


if __name__ == "__main__":
    unittest.main()
