"""Exercise the archived student comparison without either runtime."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

# Import the standalone checker without loading the NumPy network package.
FIT = Path(__file__).resolve().parents[1] / "python" / "othello_fit"
sys.path.insert(0, str(FIT))
import check_student


def fit(trainer, width=1, blocks=1):
    count = 18 * width + blocks * 18 * width**2 + 64 * width * (65 + 1)
    capture = 10 if trainer == "Student" else 0
    return {
        "trainer": trainer,
        "record_sha256": "a5" * 32,
        "width": width,
        "blocks": blocks,
        "batch": 32,
        "steps": 4,
        "group_steps": 2,
        "groups": 2,
        "loss_reads": 1,
        "augmentation": "d4-balanced",
        "separate_values": True,
        "rate": 0.001,
        "epsilon": 1e-5,
        "load_ns": 10,
        "shared_setup_ns": 20,
        "capture_ns": capture,
        "setup_ns": 20 + capture,
        "first_fit_ns": 30,
        "repeats": 2,
        "warmup_ms": 1,
        "warmup_ns": 1_025_000,
        "warmups": 5,
        "times_ns": [17, 13],
        "start_unix_ns": 100,
        "end_unix_ns": 130,
        "repeat_loss_max_spread": 0.0,
        "first_step_loss": 1.0,
        "losses": [1.0, 0.75, 0.5, 0.25],
        "first": [0.0] * count,
        "final": [0.25] * count,
    }


class StudentCheckTest(unittest.TestCase):
    def test_all_parameters_include_both_filters_and_both_heads(self):
        rust, jax = fit("Student"), fit("JAX")
        rust["first"][18] = 3
        jax["first"][27] = -4
        jax["final"][36] = -1.75
        jax["final"][-1] = 2.25
        result = check_student.compare(rust, jax)
        self.assertEqual(result["parameters"], 4260)
        self.assertEqual(result["record_sha256"], rust["record_sha256"])
        first, final = result["first"], result["final"]
        self.assertEqual(first["max_abs"], 4)
        self.assertEqual(first["max_index"], 27)
        self.assertEqual(first["jax_at_max"], -4)
        self.assertAlmostEqual(first["rmse"], 5 / math.sqrt(4260))
        self.assertEqual(first["relative_l2"], 5 / 4)
        layers = first["layers"]
        self.assertEqual(layers["stem"]["relative_l2"], 0)
        self.assertEqual(layers["blocks.0.first"]["max_abs"], 3)
        self.assertEqual(layers["blocks.0.second"]["relative_l2"], 1)
        self.assertEqual(final["max_index"], 36)
        self.assertEqual(final["layers"]["policy"]["max_index"], 36)
        self.assertEqual(final["layers"]["policy"]["count"], 4160)
        self.assertEqual(final["layers"]["value"]["max_index"], 4259)
        self.assertEqual(final["layers"]["value"]["count"], 64)

    def test_losses_include_an_interior_peak_and_an_independent_update(self):
        rust, jax = fit("Student"), fit("JAX")
        jax.update(first_step_loss=1.25, losses=[1.25, 0, 1.5, 0])
        report = check_student.compare(rust, jax)
        self.assertEqual(report["first_step_loss"]["max_abs"], 0.25)
        losses = report["losses"]
        self.assertEqual(losses["count"], 4)
        self.assertEqual(losses["max_abs"], 1)
        self.assertEqual(losses["max_step"], 3)
        self.assertEqual(losses["last_abs"], 0.25)
        self.assertEqual(losses["rmse"], math.sqrt(1.6875 / 4))

    def test_required_fields_and_solver_only_scope(self):
        rust = fit("Student")
        for key in rust:
            bad = rust.copy()
            del bad[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                check_student.validate(bad, "Student")
        for key in ["teacher", "teacher_policy", "root_weight", "learning_rates"]:
            with self.subTest(extra=key), self.assertRaises(ValueError):
                check_student.validate(rust | {key: None}, "Student")

    def test_same_shape_requires_the_same_archive_and_replay_conditions(self):
        rust, jax = fit("Student"), fit("JAX")
        for changes in [
            {"record_sha256": "b2" * 32},
            {"group_steps": 4, "groups": 1},
            {"separate_values": False},
            {"augmentation": "d4-cycle"},
            {"repeats": 1, "times_ns": [5]},
            {"warmup_ms": 0, "warmups": 0, "warmup_ns": 0},
        ]:
            peer = jax | changes
            check_student.validate(peer, "JAX")
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_student.compare(rust, peer)

    def test_invalid_settings_and_time_windows(self):
        rust = fit("Student")
        for bad in [
            {"trainer": "JAX"},
            {"record_sha256": "x" * 64},
            {"width": True},
            {"blocks": -1},
            {"batch": 64},
            {"rate": math.inf},
            {"epsilon": 0},
            {"group_steps": 3},
            {"loss_reads": 2},
            {"separate_values": 1},
            {"augmentation": "d4-unknown"},
            {"setup_ns": 20},
            {"capture_ns": 0, "setup_ns": 20},
            {"first_fit_ns": 0},
            {"warmup_ns": 999_999},
            {"warmups": 0},
            {"times_ns": [5]},
            {"times_ns": [0, 1]},
            {"times_ns": [True, 1]},
            {"times_ns": [math.nan, 1]},
            {"end_unix_ns": 129},
            {"first_step_loss": 0.5},
            {"repeat_loss_max_spread": -1},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_student.validate(rust | bad, "Student")

    def test_truncated_nonfinite_and_invalid_numeric_fields_are_fatal(self):
        jax = fit("JAX")
        for key in ("first", "final", "losses"):
            short = jax | {key: jax[key][:-1]}
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_student.validate(short, "JAX")
        for bad in [False, None, "1.0", math.nan, math.inf, -math.inf, 1e100, 1e-100]:
            for key in (
                "first",
                "final",
                "losses",
                "repeat_loss_max_spread",
                "first_step_loss",
            ):
                x = jax[key]
                value = [*x[:-1], bad] if isinstance(x, list) else bad
                with self.subTest(field=key, bad=bad), self.assertRaises(ValueError):
                    check_student.validate(jax | {key: value}, "JAX")

    def test_standalone_json_paths_reject_duplicate_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            rust, jax = Path(folder) / "burn.json", Path(folder) / "jax.json"
            for path, trainer in ((rust, "Student"), (jax, "JAX")):
                data = fit(trainer, width=2, blocks=0)
                data.update(separate_values=False, augmentation=None)
                path.write_text(json.dumps(data), encoding="utf-8")
            report = check_student.compare_files(rust, jax)
            self.assertEqual(report["parameters"], 8484)
            self.assertEqual(report["final"]["relative_l2"], 0)
            self.assertEqual(
                set(report["first"]["layers"]), {"stem", "policy", "value"}
            )
            duplicate = '{"width":2,' + rust.read_text(encoding="utf-8")[1:]
            rust.write_text(duplicate, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                check_student.compare_files(rust, jax)


if __name__ == "__main__":
    unittest.main()
