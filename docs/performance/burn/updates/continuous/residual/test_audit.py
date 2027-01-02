"""Check the compact trajectory archive without GPU libraries or large traces."""

import csv
import json
import unittest
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import audit

PROBED = {"shared84", "heads91"}


def records(name):
    with (audit.HERE / f"{name}.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def key(row):
    return row["label"], int(row["steps"]), int(row["group_steps"])


class Archive(unittest.TestCase):
    def test_trajectories_and_timed_fingerprints(self):
        timed = {
            key(r): r
            for r in records("pairs")
            if r["label"] == "matched80" or r["label"] in PROBED
        }
        traces = defaultdict(list)
        for row in records("trajectory"):
            traces[key(row)].append(row)
        extra = {(label, n, 1) for label, n, g in timed if label in PROBED and g > 1}
        self.assertEqual(traces.keys(), timed.keys() | extra)
        for (label, n, group), points in traces.items():
            self.assertEqual(
                [int(p["step"]) for p in points], list(range(group, n + 1, group))
            )
            last = points[-1]
            original = int(last["fit_group_steps"])
            ref = timed[label, n, original]
            for k in ("record_sha256", "program_sha256"):
                self.assertEqual(last[k], ref[k])
            for name in ("rust", "jax"):
                for field in ("losses", "final"):
                    suffix = f"{name}_{field}"
                    k = f"{suffix}_sha256"
                    self.assertEqual(last[f"same_{suffix}"], str(last[k] == ref[k]))
                    if group == original:
                        self.assertEqual(last[k], ref[k])
                if group == 1:
                    values = [float(p[f"loss_{name}_at_max"]) for p in points]
                    self.assertEqual(
                        audit.check.f32_digest(values), last[f"{name}_losses_sha256"]
                    )
            if group == original:
                self.assertEqual(last["weight_max_abs"], ref["final_max_abs"])
                if ref.get("final_relative_l2"):
                    self.assertEqual(
                        last["weight_relative_l2"], ref["final_relative_l2"]
                    )
                self.assertEqual(
                    max(float(p["loss_max_abs"]) for p in points),
                    float(ref["losses_max_abs"]),
                )
            for p in points:
                if ref.get("deterministic_ops_requested"):
                    self.assertEqual(
                        p["deterministic_ops_requested"],
                        ref["deterministic_ops_requested"],
                    )
                self.assertEqual(
                    p["matched_pairs"], ref["pairs"] if group == original else ""
                )
                self.assertEqual(
                    bool(p["same_weights"]),
                    group != original and int(p["step"]) % original == 0,
                )
                self.assertEqual(
                    int(p["loss_max_step"]),
                    int(p["step"]) - group + int(p["loss_max_index"]) + 1,
                )
                for prefix in ("weight", "loss"):
                    self.assertEqual(
                        abs(
                            float(p[f"{prefix}_rust_at_max"])
                            - float(p[f"{prefix}_jax_at_max"])
                        ),
                        float(p[f"{prefix}_max_abs"]),
                    )

    def test_heads91_setup_and_inputs(self):
        runs = {(r["label"], r["steps"]): r for r in records("pairs")}
        blocks = [r for r in records("blocks") if r["label"] == "heads91"]
        doc = (audit.HERE / "README.md").read_text(encoding="utf-8").splitlines()
        for steps in ("2", "12", "18", "32"):
            old, new = runs["shared84", steps], runs["heads91", steps]
            for k in ("record_sha256", "group_steps", "repeats", "warmup_ms", "seed"):
                self.assertEqual(old[k], new[k])
            self.assertEqual(new["deterministic_ops_requested"], "True")
            items = [b for b in blocks if b["steps"] == steps]
            self.assertEqual(len(items), 6)
            self.assertEqual(sum(b["first_arm"] == "jax" for b in items), 3)
            initial = []
            for name in ("rust", "jax"):
                for b in items:
                    setup = int(b[name + "_setup_ns"])
                    capture = int(b[name + "_capture_ns"])
                    self.assertTrue(0 <= capture <= setup)
                    self.assertEqual(capture > 0, name == "rust")
                first = median(
                    int(b[name + "_setup_ns"]) + int(b[name + "_first_fit_ns"])
                    for b in items
                )
                initial.append(f"{first / 1e6:,.1f}")
                for k in ("max_mean_regret", "max_value_mae"):
                    self.assertTrue(0 <= float(new[f"{name}_{k}"]) <= 2)
            self.assertIn(
                f"| {steps} | {initial[0]} | {initial[1]} | "
                f"{new['rust_max_gpu_resident_mib']} | {new['jax_max_gpu_resident_mib']} |",
                doc,
            )

    def test_next_batches(self):
        timed = {key(r): r for r in records("pairs")}
        rows = records("gates")
        indexed = {(key(r), int(r["step"])): r for r in rows}
        self.assertEqual(len(rows), len(indexed))
        expected = {
            (key(r), int(r["step"]))
            for r in records("trajectory")
            if r["label"] in PROBED and r["step"] != r["steps"]
        }
        self.assertEqual(indexed.keys(), expected)
        fields = ("loss_a", "loss_b", *audit.NORMS, *audit.COUNTS)
        for ((label, n, g), step), p in indexed.items():
            self.assertEqual(int(p["update"]), step + 1)
            counts = {}
            for k in audit.COUNTS:
                counts[k] = [int(x) for x in p[k].split("|")]
                self.assertEqual(sum(counts[k]), int(p[f"total_{k}"]))
            for sites, flips, zeros in zip(*counts.values(), strict=True):
                self.assertTrue(0 <= zeros <= flips <= sites)
            self.assertTrue(all(audit.nonnegative(float(p[k])) for k in audit.NORMS))
            original = int(p["fit_group_steps"])
            layout = timed[label, n, original]
            samples = int(layout["batch"]) * (
                2 if layout["separate_values"] == "True" else 1
            )
            sites = 64 * samples * int(layout["width"])
            self.assertEqual(counts["sites"], [sites] * (1 + 2 * int(layout["blocks"])))
            ref = indexed.get(((label, n, original), step))
            if original != g and ref:
                self.assertEqual(
                    p["same_probe"], str(all(p[k] == ref[k] for k in fields))
                )
            else:
                self.assertEqual(p["same_probe"], "")

    def test_heads91_probe_table(self):
        doc = (audit.HERE / "audit.md").read_text(encoding="utf-8").splitlines()
        data = {
            int(r["update"]): r
            for r in records("gates")
            if key(r) == ("heads91", 32, 1)
        }
        for update in (4, 5, 6, 28, 32):
            row = data[update]
            norms = (
                "delta_l2",
                "common_a_l2",
                "common_b_l2",
                "switch_a_l2",
                "switch_b_l2",
            )
            fields = " | ".join(f"{float(row[k]):.5g}" for k in norms)
            self.assertIn(f"| {update} | {row['total_flips']} | {fields} |", doc)


# Minimal paired outputs exercise trace_student's real JSONL reduction.
def example(group, rust_loss=1.0):
    work = {
        "width": 1,
        "blocks": 0,
        "batch": 32,
        "augmentation": None,
        "separate_values": False,
        "rate": 0.001,
        "epsilon": 1e-5,
        "steps": 4,
        "group_steps": group,
        "groups": 4 // group,
    }

    def lines(name, loss):
        weights = [0.0] * audit.check._parameter_count(work)
        weights[-1] = loss
        for end in range(group, 5, group):
            yield json.dumps(
                work
                | {
                    "step": end,
                    "trainer": name,
                    "weights": weights,
                    "losses": [loss] * group,
                }
            )

    def probe(_, step, left, right):
        return dict.fromkeys(audit.NORMS, 0.0) | {
            "update": step + 1,
            "loss_a": left[-1],
            "loss_b": right[-1],
            "sites": [2048],
            "flips": [1],
            "at_zero": [1],
        }

    observed = audit.trace.compare(
        lines("Student", rust_loss), lines("JAX", 0.5), group, probe=probe
    )
    return observed | {
        "record_sha256": "c" * 64,
        "program_sha256": "e" * 64,
        "deterministic_ops_requested": True,
    }


def timed_input(fit):
    order = ["jax", "rust"]
    run = {
        k: fit[k]
        for k in ("record_sha256", "program_sha256", "deterministic_ops_requested")
    }
    arms = {}
    index = {"label": "case", "pairs": "1"} | {k: str(v) for k, v in run.items()}
    work = fit["workload"]
    index.update({k: str(v) if v is not None else "" for k, v in work.items()})
    for name, trainer, loss in (("rust", "Student", 1.0), ("jax", "JAX", 0.5)):
        hashes = fit["f32_sha256"][name]
        arms[name] = work | {
            "trainer": trainer,
            "record_sha256": fit["record_sha256"],
            "losses": [loss] * 4,
            "f32_sha256": hashes,
        }
        for k, v in hashes.items():
            index[f"{name}_{k}_sha256"] = v
    pair = {
        "order": order,
        "arms": arms,
        "accuracy": {"final": fit["checkpoints"][-1]["weights"]},
    }
    return {"run": run | {"order": [order]}, "pairs": [pair]}, index


class Verification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = example(2)
        cls.timed, cls.index = timed_input(cls.fit)

    def test_combined_or_split_reports(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            index = out / "pairs.csv"
            with index.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.index))
                writer.writeheader()
                writer.writerow(self.index)
            for name, row in (
                ("fit", self.fit),
                ("timed", self.timed),
                ("run", self.timed["run"]),
                ("pair-0", self.timed["pairs"][0]),
            ):
                (out / f"{name}.json").write_text(json.dumps(row), encoding="utf-8")
            args = [
                "--index",
                str(index),
                "--out",
                tmp,
                "--traces",
                "case",
                str(out / "fit.json"),
                "--pairs",
                "case",
            ]
            audit.main([*args, str(out / "timed.json"), "--write"])
            audit.main([*args, tmp])
            (out / "pair-0.json").rename(out / "pair-1.json")
            with self.assertRaisesRegex(ValueError, "pair files"):
                audit.main([*args, tmp])

    def test_every_pair_and_index_must_agree(self):
        for bad in (
            {"program_sha256": "f" * 64},
            {"rust_final_sha256": "d" * 64},
            {"group_steps": "4"},
            {"pairs": "2"},
            {"deterministic_ops_requested": "False"},
        ):
            with self.assertRaises(ValueError):
                audit.verify_timed(self.fit, self.timed, self.index | bad)
        timed = deepcopy(self.timed)
        timed["run"]["order"] *= 2
        second = deepcopy(timed["pairs"][0])
        timed["pairs"].append(second)
        second["arms"]["jax"]["f32_sha256"]["final"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "timed jax"):
            audit.verify_timed(self.fit, timed, self.index | {"pairs": "2"})

    def test_six_pairs_with_worker_metadata(self):
        order = audit.export.worker_order(103003, 6)
        self.assertEqual("".join(p[0][0] for p in order), "jjrrrj")
        run = self.timed["run"] | {"order": order, "seed": 103003}
        pair = self.timed["pairs"][0] | {
            k: run[k] for k in ("program_sha256", "deterministic_ops_requested")
        }
        timed = {"run": run, "pairs": [pair | {"order": p} for p in order]}
        index = self.index | {"pairs": "6"}
        self.assertEqual(audit.verify_timed(self.fit, timed, index), 6)
        timed["pairs"][-1]["deterministic_ops_requested"] = False
        with self.assertRaisesRegex(ValueError, "deterministic"):
            audit.verify_timed(self.fit, timed, index)

    def test_timed_history_and_final_summary(self):
        bad = deepcopy(self.fit)
        bad["checkpoints"][0]["losses"]["rmse"] += 1.0
        with self.assertRaisesRegex(ValueError, "loss history"):
            audit.verify_timed(bad, self.timed, self.index)
        bad = deepcopy(self.fit)
        bad["checkpoints"][-1]["weights"]["max_index"] = 0
        with self.assertRaisesRegex(ValueError, "weight summary"):
            audit.verify_timed(bad, self.timed, self.index)

    def test_different_group_results_are_observations(self):
        for changed in (False, True):
            alternate = example(1, 2.0 if changed else 1.0)
            data = list(audit.trajectory("case", alternate, self.fit, 1))
            self.assertIsNone(data[0][0]["same_weights"])
            self.assertIsNone(data[0][1]["same_probe"])
            self.assertIs(data[1][1]["same_probe"], not changed)
            last, gate = data[-1]
            self.assertIsNone(gate)
            self.assertIsNone(last["matched_pairs"])
            self.assertIs(last["same_weights"], not changed)
            self.assertIs(last["same_rust_losses"], not changed)
            self.assertIs(last["same_rust_final"], not changed)
            self.assertTrue(last["same_jax_final"])

    def test_bad_layout_and_probe(self):
        bad = deepcopy(self.fit)
        first = bad["checkpoints"][0]
        first["weights"]["layers"]["value"]["max_index"] = 0
        with self.assertRaisesRegex(ValueError, "peak index"):
            list(audit.trajectory("case", bad, self.fit, 1))
        for override in (
            {"update": 2},
            {"delta_l2": float("nan")},
            {"sites": [1]},
            {"at_zero": [2]},
            {"flips": [2049]},
        ):
            with self.assertRaises(ValueError):
                audit.probe(bad["workload"], 2, first["next_batch"] | override)

    def test_incomplete_or_unrelated_single_step_trace(self):
        bad = example(1)
        for override in (
            {"program_sha256": "a" * 64},
            {"matched_pairs": 1},
            {"deterministic_ops_requested": False},
            {"checkpoints": bad["checkpoints"][1:]},
            {"record_sha256": "d" * 64},
        ):
            with self.assertRaises(ValueError):
                list(audit.trajectory("case", bad | override, self.fit, 1))
        bad["checkpoints"][1].pop("next_batch")
        with self.assertRaisesRegex(ValueError, "next-batch probe"):
            list(audit.trajectory("case", bad, self.fit, 1))


if __name__ == "__main__":
    unittest.main()
