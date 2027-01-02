"""Exercise archive checks using the upstream synthetic paired reports."""

import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import controls

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests"))
from q_control.test_control_evidence import comparison


def report(native):
    # A single slow JAX-comparison pair shifts the pooled tail only.
    data = comparison([103] * 11 + [103 if native else 200], repeat=21, control=native)
    data.update(accelerator=["NVIDIA Test, 550"], isolated_workers=True)
    if native:
        data["reference_sha256"] = "d" * 64
    trial = next(iter(data["results"].values()))
    trial["backend"] = "gpu"
    trial["memory"] = {
        side: {
            "peak_mib": 6,
            "resident_mib": 4,
            "anonymous_mib": 1,
            "anon_huge_mib": 0,
            "gpu_resident_mib": 50,
        }
        for side in ("rust", data["peer"])
    }
    trial["starts"] = [{"memory": trial["memory"]}] * data["blocks"]
    for op in controls.OPS:
        trial[op].update(
            clocks={"matched": data["blocks"], "missing": 0, "limit": 0},
            scheduler={side: {"median": 0, "max": 0.2} for side in trial["memory"]},
        )
    return data


class Archive(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        for name in ("native", "jax"):
            (root / f"{name}.json").write_text(json.dumps(report(name == "native")))
        source = self.source = root / "source"
        controls.write(source, controls.rebuild(root, {"native", "jax"}, "test"))
        for path in root.glob("*.json"):
            path.rename(source / path.name)
        self.panel = [source, "alias/base", "jax=alias/jax"]
        self.tables = controls.merge([self.panel])

    def test_same_program_does_not_count_toward_margin(self):
        data = report(True)
        data["reference_sha256"] = data["program_sha256"]
        (self.root / "noise.json").write_text(json.dumps(data))
        src = self.root / "controls"
        controls.write(src, controls.rebuild(self.root, {"noise"}, "noise"))
        rows = controls.merge([[src, "base/base"]])
        result = controls.summarize(rows)["contrasts"]["base/base"]
        self.assertEqual(result["infer_median"]["margin"], {"control": 1})
        rows["evidence"][0]["status"] = "within"
        with self.assertRaises(ValueError):
            controls.summarize(rows)

    def test_rebuild_and_round_trip(self):
        data = controls.merge([self.panel], raw=True)
        self.assertEqual(data, self.tables)
        expected = controls.summarize(data)
        self.assertEqual(expected["rows"], {"timings": 4, "evidence": 8, "memory": 10})
        # A consistent 3% slowdown is detectable and within the 5% margin.
        metric = expected["contrasts"]["alias/jax"]["train_median"]
        self.assertEqual(metric["holm_slowdowns"], 1)
        self.assertEqual(metric["margin"], {"within": 1})
        tail = expected["contrasts"]["alias/jax"]["train_p95"]
        self.assertEqual(tail["margin"], {"unresolved": 1})
        self.assertEqual(tail["paired_range"], [1.03, 1.03])
        self.assertEqual(tail["pooled_range"], [2.0, 2.0])
        dest = self.root / "archive"
        controls.write(dest, data)
        archived = controls.read(dest)
        self.assertEqual(archived, data)
        for rows in archived.values():
            rows.reverse()
        self.assertEqual(controls.summarize(archived), expected)
        with self.assertRaises(FileExistsError):
            controls.write(dest, data)

    def test_incomplete_or_duplicate_measurement(self):
        for name in controls.TABLES:
            for duplicate in (False, True):
                with self.subTest(name=name, duplicate=duplicate):
                    tables = deepcopy(self.tables)
                    rows = tables[name]
                    if duplicate:
                        rows.append(rows[0])
                    else:
                        rows.pop()
                    with self.assertRaises(ValueError):
                        controls.summarize(tables)

    def test_cross_checks(self):
        for table, key, value in (
            ("timings", "clocks_matched", "11"),
            ("timings", "clocks_limit", "0.1"),
            ("timings", "rust_p95_us", "2"),
            ("timings", "peer_per_second", "1"),
            ("timings", "max_abs_weight", "nan"),
            ("evidence", "candidate", "unknown"),
            ("evidence", "replay", "b" * 12),
            ("evidence", "family_size", "3"),
            ("evidence", "paired_ratio", "1.02"),
            ("evidence", "legacy_regression", "False"),
            ("evidence", "status", "outside"),
            ("evidence", "drop_one_high", "1.050001"),
            ("memory", "engine", "unknown"),
            ("memory", "rust_max_mib", "5"),
            ("memory", "paired_observed", "11"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                tables = deepcopy(self.tables)
                tables[table][0][key] = value
                controls.summarize(tables)

    def test_unresolved_pooled_tail_cannot_be_relabelled(self):
        tail = next(
            r
            for r in self.tables["evidence"]
            if r["trial"] == "jax" and r["metric"] == "p95"
        )
        self.assertLess(float(tail["family_high"]), 1.05)
        self.assertGreater(float(tail["pooled_ratio"]), 1.05)
        tail["status"] = "within"
        with self.assertRaisesRegex(ValueError, "mismatched status"):
            controls.summarize(self.tables)

    def test_native_pair_requires_matching_modes(self):
        for table, rows in self.tables.items():
            for r in rows:
                if r["trial"] != "native":
                    continue
                if table == "memory":
                    r["peer_engine"] = "other"
                elif r["op"] == "train":
                    r["peer"] = "other"
        with self.assertRaisesRegex(ValueError, "mismatched peer"):
            controls.summarize(self.tables)

    def test_wrong_labels_or_repeated_source(self):
        for panels in (
            [self.panel, self.panel],
            [[*self.panel, "absent=x/y"]],
            [[*self.panel, "jax=x/y"]],
            [[self.source, "alias/base"]],
            [[self.source, "alias/base", "jax=other/jax"]],
        ):
            with self.assertRaises(ValueError):
                controls.summarize(controls.merge(panels))

    def test_raw_audit_uses_per_call_evidence(self):
        trial = self.source / "native.json"
        data = json.loads(trial.read_text())
        next(iter(data["results"].values()))["train"]["rust"]["first_ns"] += 1
        trial.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "differs from JSON"):
            controls.merge([self.panel], raw=True)
        trial.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete trial set"):
            controls.merge([self.panel], raw=True)


if __name__ == "__main__":
    unittest.main()
