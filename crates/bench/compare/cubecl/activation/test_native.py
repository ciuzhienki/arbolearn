"""Exercise the paired driver and its compact archive without a GPU or NumPy."""

import json
import sys
import unittest
from copy import deepcopy
from itertools import count
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tests")]

import analyze_native as audit
import pair_native as native
from pair_native import driver
from test_gradient_clocks import EPOCH, reading
from test_student_check import fit


def report(*, mhz=1000, different=False, signed_zero=False):
    slots = count(100, 200)

    def execute(name):
        at = next(slots)
        candidate = name == "candidate"
        row = fit("Student")
        row.update(start_unix_ns=EPOCH + at, end_unix_ns=EPOCH + at + 100)
        if candidate and signed_zero:
            row["first"][1] = -0.0
        samples = [
            reading(at + offset, mhz if candidate else 1000)
            for offset in (-10, 20, 70, 110)
        ]
        memory = {"peak_mib": 70, "resident_mib": 40, "gpu_resident_mib": 50}
        memory["cuda"] = {"cuda": ["libcuda.so"]}
        memory["_images"] = {"cuda": {(1, 2 if candidate and different else 1)}}
        return row, samples, memory, 2_000_000

    run = {
        "order": native.schedule(13, 4),
        "seed": 13,
        "program_sha256": {"base": "b" * 64, "candidate": "c" * 64},
        "record_sha256": fit("Student")["record_sha256"],
        "clock_interval_ns": driver.POLL_NS,
        "clock_rule": driver.clock_rule(),
    }
    quality = driver.quality_student
    with (
        patch.object(quality, "_panel", return_value=([{0: 1}], None, None)),
        patch.object(quality, "_predict", return_value=[(0, 1.0)]),
    ):
        pairs = [native.measure(order, execute, {}) for order in run["order"]]
    result = {"run": run, "pairs": pairs, "summary": native.summary(pairs, 4)}
    return json.loads(json.dumps(result, allow_nan=False))


class NativePairs(unittest.TestCase):
    def test_balanced_and_serial(self):
        data = report()
        result = audit.analyze(data)
        self.assertEqual(result["clock_pass_by_first"], {"base": 2, "candidate": 2})
        self.assertFalse(result["diagnostic_only"])
        self.assertNotIn("_images", data["pairs"][0]["arms"]["base"]["memory"])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            native.measure(["base", "base"], None, {})
        pairs = data["pairs"]
        i, j = [k for k, p in enumerate(pairs) if p["order"][0] == "candidate"]
        # Same durations, digests, worker order and summary. Only the timestamps
        # reveal that a measurement has been counted twice.
        pairs[j] = deepcopy(pairs[i])
        with self.assertRaisesRegex(ValueError, "student windows"):
            audit.analyze(data)

    def test_clock_coverage_and_boundary(self):
        self.assertEqual(audit.analyze(report(mhz=1050))["clock_pass"], 4)
        for mhz, issue in [(1051, "clock_drift"), (None, "candidate.missing_mhz")]:
            result = audit.analyze(report(mhz=mhz))
            self.assertEqual(result["clock_issues"][issue], 4)
            self.assertIsNone(result["paired"]["median"]["clock_only"])
            self.assertTrue(result["diagnostic_only"])
            audit.family({"timing": result})
            self.assertIsNone(result["paired"]["median"]["regression"])

    def test_cuda_file_identity_and_incomplete_evidence(self):
        self.assertEqual(audit.analyze(report(different=True))["file_pass"], 0)
        # Failed procfs reads retain the timing results with a negative verdict.
        data = report()
        pair = data["pairs"][0]
        pair["arms"]["candidate"]["memory"]["cuda"] = None
        pair["cuda_files"] = driver.compare_cuda_files({}, {})
        data["summary"] = native.summary(data["pairs"], 4)
        result = audit.analyze(data)
        self.assertEqual(result["file_pass"], 3)
        self.assertTrue(result["diagnostic_only"])
        data = report()
        pair = data["pairs"][0]
        del pair["cuda_files"]
        with self.assertRaisesRegex(ValueError, "CUDA audit"):
            audit.analyze(data)
        data = report()
        data["pairs"][0]["arms"]["base"]["memory"]["cuda"]["cuda"] = []
        with self.assertRaisesRegex(ValueError, "CUDA mappings"):
            audit.analyze(data)

    def test_signed_zero_is_a_real_weight_difference(self):
        data = report(signed_zero=True)
        result = audit.analyze(data)
        self.assertEqual(result["exact_pairs"], 0)
        self.assertTrue(result["diagnostic_only"])
        diff = data["pairs"][0]["mismatches"]["first"]
        self.assertEqual(diff["max_abs"], 0.0)
        diff["candidate"] = 0.0
        with self.assertRaisesRegex(ValueError, "weight error"):
            audit.analyze(data)

    def test_missing_and_changed_evidence(self):
        for field in ("losses", "first_step_loss", "clocks", "times_ns", "memory"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                data = report()
                del data["pairs"][0]["arms"]["base"][field]
                audit.analyze(data)
        data = report()
        data["pairs"][0]["arms"]["base"]["losses"][-1] += 1
        with self.assertRaisesRegex(ValueError, "loss digest"):
            audit.analyze(data)
        data = report()
        data["pairs"][0]["arms"]["base"]["clocks"]["samples"][1]["sm_mhz"] = 990
        with self.assertRaisesRegex(ValueError, "clock coverage"):
            audit.analyze(data)

    def test_seeded_order_binary_and_record_hashes_are_audited(self):
        data = report()
        for order, pair in zip(data["run"]["order"], data["pairs"], strict=True):
            order.reverse()
            pair["order"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            audit.analyze(data)
        data = report()
        data["run"]["program_sha256"]["base"] = "short"
        with self.assertRaisesRegex(ValueError, "binaries"):
            audit.analyze(data)
        data = report()
        data["pairs"][-1]["arms"]["base"]["record_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "workload"):
            audit.analyze(data)


if __name__ == "__main__":
    unittest.main()
