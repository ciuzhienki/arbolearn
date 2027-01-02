"""Validate the off-policy exchange without building Rust or importing JAX."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))

import off_policy


def fixture(*, continuous=False, gpu=False):
    # First four rows from the Rust example. Two lanes with two steps each.
    rows = [
        [-63 / 32, 0.0, -63 / 32, -63 / 32, 0.0, 1 / 32],
        [-46 / 32, 63 / 64, -40 / 32, -32 / 32, 13 / 32, 8 / 32],
        [-29 / 32, 62 / 64, -17 / 32, -1 / 32, 26 / 32, 15 / 32],
        [-12 / 32, 61 / 64, 6 / 32, 30 / 32, 6 / 32, 22 / 32],
    ]
    if continuous:
        for row in rows:
            row[1] = row[4] = 1.0

    def targets(i, retrace):
        r, d = rows[i][:2]
        reward, discount, v, q, pi, mu = rows[i + 1]
        weight = min(pi / mu, 1.0) if retrace else pi
        last = reward + 0.97 * discount * 0.75
        return [r + 0.97 * d * (v + 0.85 * weight * (last - q)), last]

    result = {"inputs": rows}
    for name in ("tree", "retrace"):
        sample = {
            "targets": [targets(i, name == "retrace") for i in (0, 2)],
            "ms": [2.0, 3.0],
        }
        for key in ("packed", "prepare_cpu", "direct", "columns"):
            sample[key] = [90.0, 2.0, 3.0]
        for key in ("gpu", "prepare_gpu"):
            sample[key] = [70.0, 4.0, 5.0] if gpu else None
        result[name] = sample
    return result


class TrajectoryFixture(unittest.TestCase):
    def test_preserve_shape_and_drop_only_the_extra_cold_samples(self):
        for continuous in (True, False):
            for gpu in (True, False):
                data = fixture(continuous=continuous, gpu=gpu)
                arrays, methods = off_policy.checked_fixture(data, 2, 2, 2, continuous)
                self.assertEqual([a.shape for a in arrays], [(2, 2)] * 3 + [(2, 1)] * 3)
                self.assertEqual(set(methods), {"tree", "retrace"})
                for expected, error, times in methods.values():
                    self.assertEqual(expected.shape, (2, 2))
                    self.assertLessEqual(error, 1e-12)
                    self.assertEqual(times["Rust"], [2.0, 3.0])
                    self.assertEqual(times["direct"], [2.0, 3.0])
                    self.assertEqual(times.get("gpu"), [4.0, 5.0] if gpu else None)

    def test_reject_the_other_fixture_even_with_self_consistent_targets(self):
        for continuous in (True, False):
            data = fixture(continuous=not continuous)
            with self.assertRaisesRegex(ValueError, "discount"):
                off_policy.checked_fixture(data, 2, 2, 2, continuous)

    def test_check_all_columns_even_if_the_recurrence_ignores_the_row(self):
        for column in range(6):
            data = fixture(continuous=True)
            data["inputs"][0][column] += 1 / 64
            with (
                self.subTest(column=column),
                self.assertRaisesRegex(ValueError, "continuous fixture"),
            ):
                off_policy.checked_fixture(data, 2, 2, 2, True)

    def test_require_the_recorded_layout_and_numeric_types(self):
        data = fixture()
        data["inputs"] = [data["inputs"][:2], data["inputs"][2:]]
        with self.assertRaisesRegex(ValueError, "inputs"):
            off_policy.checked_fixture(data, 2, 2, 2, False)
        data = fixture()
        with self.assertRaisesRegex(ValueError, "tree targets"):
            off_policy.checked_fixture(data, 1, 4, 2, False)
        data["inputs"][0][1] = False
        with self.assertRaisesRegex(ValueError, "inputs"):
            off_policy.checked_fixture(data, 2, 2, 2, False)
        for invalid in (True, None, float("inf")):
            data = fixture()
            data["retrace"]["targets"][0][0] = invalid
            with self.assertRaisesRegex(ValueError, "retrace targets"):
                off_policy.checked_fixture(data, 2, 2, 2, False)

    def test_reject_incomplete_or_mixed_timing_paths(self):
        for key, invalid in (
            ("gpu", [1, 2, 3]),
            ("prepare_gpu", [1, 2, 3]),
            ("columns", None),
            ("direct", [1, 2]),
            ("ms", [1, 2, 3]),
            ("packed", [True, 2, 3]),
            ("prepare_cpu", [1, 0, 3]),
            ("ms", [1, float("nan")]),
        ):
            data = fixture()
            data["retrace"][key] = invalid
            with self.subTest(key=key), self.assertRaises(ValueError):
                off_policy.checked_fixture(data, 2, 2, 2, False)
        data = fixture(gpu=True)
        del data["retrace"]["prepare_gpu"]
        with self.assertRaisesRegex(ValueError, "missing prepare_gpu"):
            off_policy.checked_fixture(data, 2, 2, 2, False)

    def test_reject_bad_retrace_before_timing_tree_backup(self):
        data = fixture(continuous=True)
        data["retrace"]["targets"][0][0] += 1
        args = SimpleNamespace(
            executable=Path("off_policy"),
            continuous=True,
            repeat=2,
            paired_scan=True,
            native=True,
        )
        with (
            patch("off_policy.subprocess.check_output", return_value=json.dumps(data)),
            patch("off_policy.measure_native") as measure,
            self.assertRaisesRegex(AssertionError, "retrace"),
        ):
            off_policy.compare(args, 2, 2, None, None, None)
        measure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
