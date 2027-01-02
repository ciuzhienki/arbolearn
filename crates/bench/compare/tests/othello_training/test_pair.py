"""Check device timing contracts without importing either accelerator."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import pair

RUST = """cuDNN device_trial=0 device_ms=1000
cuDNN trial=0 steps=5 ms=1010
cuDNN device_trial=1 device_ms=9
cuDNN device_trial=2 device_ms=11
cuDNN repeat_weights_max_spread=0e0
first_loss=2.4
loss_window=3 recent_loss=0.08
"""


class LossCurve(unittest.TestCase):
    def test_after_timing_and_first_peak_on_ties(self):
        left = pair.read_fit(RUST + "loss_curve=[2.4,1.5,1.25]\n")
        right = pair.Fit([5, 4, 3], 2.4, 1.0, 0, [2.4, 1.0, 0.75])
        result = pair.loss_curve("pair", left, right, 3)
        self.assertEqual(result["peak_update"], 2)
        self.assertEqual(result["max_gap"], 0.5)
        self.assertEqual(result["rust"], left.curve)
        self.assertEqual(result["jax"], right.curve)
        self.assertEqual(left.latency(), pair.read_fit(RUST).latency())
        with self.assertRaises(ValueError):
            pair.loss_curve("pair", left, right, 2)
        with self.assertRaises(ValueError):
            pair.loss_curve("pair", left, pair.read_fit(RUST), 3)

    def test_bad_curves(self):
        for bad in ["null", "[]", "true", "[2.4,true]", "[2.4,NaN]", "[0.1]"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pair.read_fit(RUST + "loss_curve=" + bad)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pair.read_fit(RUST + "loss_curve=[2.4]\n" * 2)


class LongerFits(unittest.TestCase):
    @staticmethod
    def inputs(steps):
        return {
            "width": 16,
            "blocks": 2,
            "weights": [-0.0, 1.0],
            "holdout": 1,
            "source": "children",
            "positions": [[1], [2]],
            "features": [[3], [4]],
            "value_features": [[5], [6]],
            "value_labels": [1, -1],
            "epsilon": 1e-5,
            "rate": 0.001,
            "ms": [7, 3, 4],
            "augmentation": "d4-cycle",
            "losses": [1.0] * steps,
            "policy_batches": [[0, 1] for _ in range(steps)],
            "value_batches": [[1, 0] for _ in range(steps)],
        }

    def test_validate_data_initialization_and_both_batch_streams(self):
        before = self.inputs(2)
        after = self.inputs(3)
        self.assertEqual(pair.extension(before, after), (2, 3))
        for key, value in [
            ("weights", [0.0, 1.0]),
            ("value_labels", [0, 0]),
            ("value_positions", []),
            ("width", 32),
            ("source", "roots"),
            ("augmentation", "d4"),
            ("holdout", 0),
            ("shuffle_seed", 1),
            ("policy_batches", [[0, 1], [1, 0], [0, 1]]),
            ("value_batches", [[1, 0]] * 2),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                pair.extension(before, {**after, key: value})
        for count in [1, 2]:
            with self.assertRaisesRegex(ValueError, "more updates"):
                pair.extension(before, self.inputs(count))

    def test_identical_row_prefix_can_receive_different_views(self):
        with (
            mock.patch(
                "training_views.orientations", side_effect=[np.zeros(4), np.ones(6)]
            ),
            self.assertRaisesRegex(ValueError, "orientations"),
        ):
            pair.extension(self.inputs(2), self.inputs(3))

    def test_alt_record_is_used_only_by_rust_and_repeats_come_from_jax(self):
        shorter = self.inputs(2)
        longer = {**self.inputs(3), "ms": [8, 9]}
        data = {"short": shorter, "long": longer}
        calls = []

        def reference(config):
            calls.append(str(config.file))
            return {
                "times": [2, 11, 12],
                "first_loss": 2.4,
                "recent_loss": 0.08,
                "spread": 0.0,
            }

        def native(config):
            calls.append((str(config.file), config.repeat))
            return pair.read_fit(RUST)

        module = types.SimpleNamespace(
            load=lambda path: copy.deepcopy(data[str(path)]), run=reference
        )
        args = [
            "--runner",
            sys.executable,
            "--math",
            "fma",
            "--longer-record",
            "long",
            "short",
        ]
        with (
            mock.patch.dict(sys.modules, replay_jax=module),
            mock.patch.object(pair, "rust", side_effect=native),
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            pair.main(args)
            self.assertIn("rust_steps=3 jax_steps=2", output.getvalue())
            self.assertEqual(calls, [("long", 2), "short"])
            calls.clear()
            with self.assertRaises(SystemExit):
                pair.main([*args, "short"])
            data["bad"] = {**longer, "positions": []}
            with self.assertRaises(SystemExit):
                pair.main([*args, "short", "--longer-record", "bad"])
            self.assertEqual(calls, [])


class TimingTest(unittest.TestCase):
    def test_latency_excludes_cold_and_matches_nearest_rank(self):
        fit = pair.read_fit(RUST)
        self.assertEqual(fit.latency(), (10.0, 11.0))
        wide = pair.Fit([400.0, *range(1, 21)], 0.0, 0.0, 0.0)
        self.assertEqual(wide.latency(), (10.5, 19.0))
        with self.assertRaises(ValueError):
            pair.compare("mixed", fit, wide, 2)
        # Both have the same median. The slower p95 fails independently.
        with contextlib.redirect_stdout(io.StringIO()):
            flat = pair.Fit([5, 10, 10], 2.4, 0.09, 0.1)
            self.assertEqual(pair.compare("tail", fit, flat, 2), (True, False))

    def test_missing_reordered_and_nonfinite_trials_fail(self):
        for before, after in [
            ("trial=2", "trial=3"),
            ("device_trial=0", "host_trial=0"),
            ("device_ms=9", "ms=9"),
            ("device_ms=11", "device_ms=nan"),
            ("first_loss=2.4", "first_loss=inf"),
            ("recent_loss=0.08", ""),
            ("spread=0e0", "spread=-0.1"),
            ("first_loss=2.4", "first_loss=1\\nfirst_loss=2.4"),
        ]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                pair.read_fit(RUST.replace(before, after))

    def test_counterbalanced_blocks_preserve_the_shared_schedule(self):
        events = []

        def refit(config):
            events.append((config.file, config.device))
            self.assertEqual(config.policy_decay, 1.0)
            self.assertEqual(config.target_temperature, 0.55)
            self.assertEqual(config.average, [32, 4])
            if config.device == "rust":
                self.assertEqual(config.repeat, 2)
                self.assertEqual(config.math, "winograd-rows")
                return pair.read_fit(RUST)
            self.assertTrue(config.combine)
            self.assertEqual(config.precision, "highest")
            return {
                "times": [5, 10, 10],
                "first_loss": 2.4,
                "recent_loss": 0.09,
                "spread": 0.1,
            }

        module = types.SimpleNamespace(load=lambda _: {"ms": [4, 5, 6]}, run=refit)
        args = [
            "--runner",
            __file__,
            "--math",
            "winograd-rows",
            "a",
            "b",
            "--",
            "--average",
            "32",
            "4",
            "--target-temperature",
            "0.55",
            "--policy-decay",
            "1",
        ]
        with (
            mock.patch.dict(sys.modules, replay_jax=module),
            mock.patch.object(pair, "rust", refit),
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            pair.main(args)
            self.assertIn("median_no_slower=2 p95_no_slower=0", out.getvalue())
            self.assertEqual(
                events,
                [
                    (Path("a"), "rust"),
                    (Path("a"), "gpu"),
                    (Path("b"), "gpu"),
                    (Path("b"), "rust"),
                ],
            )
            with self.assertRaises(SystemExit):
                pair.main(["--require-no-slower", *args])
            with self.assertRaises(SystemExit):
                pair.main([*args, "--export", "accidental"])

    def test_recipe_comparison_keeps_the_inputs_and_timer_fixed(self):
        jax = mock.Mock(return_value=vars(pair.read_fit(RUST)))
        module = types.SimpleNamespace(load=lambda _: {"ms": [4, 5, 6]}, run=jax)
        with (
            mock.patch.dict(sys.modules, replay_jax=module),
            mock.patch.object(pair, "rust", return_value=pair.read_fit(RUST)) as rust,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            shared = ["--peak-rate", "0.0032", "--warmup", "4"]
            left = ["--average", "12", "1", "--target-temperature=0.425"]
            right = ["--average", "4", "1", "--target-temperature", "0.35"]
            pair.main(
                [
                    "--runner",
                    __file__,
                    "--cpu",
                    "example",
                    "--",
                    *shared,
                    "--jax-only",
                    *right,
                    "--rust-only",
                    *left,
                ]
            )
            r, j = rust.call_args.args[0], jax.call_args.args[0]
            self.assertEqual((r.file, j.file), (Path("example"), Path("example")))
            self.assertEqual((r.device, j.device), ("rust", "cpu"))
            self.assertTrue(j.time_host)
            self.assertEqual((r.warmup, j.warmup), (4, 4))
            self.assertEqual(
                (r.target_temperature, j.target_temperature), (0.425, 0.35)
            )
            self.assertEqual((r.average[0], j.average[0]), (12, 4))
            report = next(
                s for s in out.getvalue().splitlines() if s.startswith("recipes=")
            )
            self.assertEqual(
                json.loads(report.split("=", 1)[1]),
                {"rust": shared + left, "jax": shared + right},
            )

    def test_recipe_sections_cannot_override_controls_or_hide_conflicts(self):
        runner = ["--runner", __file__, "--cpu", "example", "--"]
        with (
            mock.patch.dict(sys.modules, replay_jax=mock.Mock()) as modules,
            mock.patch.object(pair, "rust") as rust,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            for tokens in (
                ["--rust-only", "--device=gpu"],
                ["--jax-only", "--export", "bogus"],
                ["--rust-only", "--repeat", "1"],
                ["--jax-only", "--precision", "default"],
                ["--warmup=2", "--rust-only", "--warmup", "4"],
                ["--jax-only", "--average", "4", "1", "--jax-only"],
                ["--rust-only", "--jax-only", "--warmup=4"],
                ["--average", "4", "--rust-only", "1"],
            ):
                with self.subTest(tokens=tokens), self.assertRaises(SystemExit):
                    pair.main([*runner, *tokens])
            with self.assertRaises(SystemExit):
                pair.main(["--loss-curve", *runner, "--rust-only", "--warmup", "4"])
            rust.assert_not_called()
            modules["replay_jax"].load.assert_not_called()

    def test_cpu_times_cannot_replace_or_mix_with_gpu_measurements(self):
        log = """Winograd trial=0 steps=32 ms=101.2
Winograd trial=1 steps=32 ms=55.0
Winograd repeat_weights_max_spread=0
first_loss=0.24
recent_loss=0.11
"""
        self.assertEqual(pair.read_fit(log, cpu=True).times, [101.2, 55.0])
        with self.assertRaises(ValueError):
            pair.read_fit(log)
        for invalid in (
            RUST,
            log.replace("Winograd", "Burn"),
            log.replace("trial=0", "trial=1"),
            log + "cuDNN device_ms=2",
        ):
            with self.assertRaises(ValueError):
                pair.read_fit(invalid, cpu=True)

    def test_cpu_dispatch_and_timer(self):
        jax = mock.Mock(return_value=vars(pair.read_fit(RUST)))
        module = types.SimpleNamespace(load=lambda _: {"ms": [4, 5, 6]}, run=jax)
        args = ["--runner", __file__, "--cpu", "example"]
        with (
            mock.patch.dict(sys.modules, replay_jax=module),
            mock.patch.object(pair, "rust", return_value=pair.read_fit(RUST)) as rust,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            for flags in ([], ["--dispatch", "scan"]):
                pair.main([*args, *flags])
                config = jax.call_args.args[0]
                self.assertEqual(config.device, "cpu")
                self.assertTrue(config.time_host and config.combine and config.prebatch)
                self.assertFalse(config.time_loss)
                self.assertEqual(config.stepwise, not flags)
                self.assertIsNone(rust.call_args.args[0].math)
            for flags in ([], ["--indexed"]):
                pair.main(["--runner", __file__, "--math", "fma", "example", *flags])
                config = jax.call_args.args[0]
                self.assertEqual(config.device, "gpu")
                self.assertTrue(config.time_loss and config.combine)
                self.assertFalse(config.time_host or config.stepwise)
                self.assertEqual(config.prebatch, not flags)
            with self.assertRaises(SystemExit):
                pair.main(["--math", "winograd", *args])

    def test_invalid_locality_stops_before_loading_records_or_creating_files(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(pair.subprocess, "run") as run,
        ):
            target = Path(tmp) / "quality"
            save = ["--save-quality", str(target)]
            option = "--quality-locality"
            valid = [option, "1", "2", "0.93"]
            cases = [
                (valid, "requires --save-quality"),
                (save + valid + valid, "only once"),
                (save + [option, "0.5", "1", "1"], "expected a grid radius"),
            ]
            for values in (
                ("-1", "1", "1"),
                (str(sys.maxsize + 1), "1", "1"),
                ("1", "-0.01", "1"),
                ("1", "1", "nan"),
                ("1", "inf", "0"),
                ("1", "1", "3.5e38"),
            ):
                cases.append((save + [option, *values], "invalid radius"))
            symmetry = ["--quality-symmetry", "0.25", "0.875"]
            cases.extend(
                [
                    (symmetry, "requires --save-quality"),
                    (save + symmetry * 2, "only once"),
                ]
            )
            for blend, gain in [
                ("-1", "0"),
                ("1.01", "1"),
                ("nan", "1"),
                ("0.5", "-1"),
                ("0", "inf"),
                ("0", "3.5e38"),
            ]:
                cases.append(
                    (save + ["--quality-symmetry", blend, gain], "invalid symmetry")
                )
            for options, message in cases:
                err = io.StringIO()
                with self.subTest(options=options), contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit):
                        pair.main(
                            ["--runner", sys.executable, "--cpu", *options, "record"]
                        )
                    self.assertIn(message, err.getvalue())
                    self.assertFalse(target.exists())
            run.assert_not_called()

    def test_quality_export_groups_all_warm_fits_before_the_timing_gate(self):
        def reference(config):
            pair.replay.write_warm(config.export_warm, [[1.0], [2.0]])
            return {
                "times": [1, 1, 1],
                "first_loss": 2.4,
                "recent_loss": 0.08,
                "spread": 1.0,
            }

        module = types.SimpleNamespace(load=lambda _: {"ms": [2, 2, 2]}, run=reference)
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(sys.modules, replay_jax=module),
            mock.patch.object(
                pair.subprocess,
                "run",
                return_value=types.SimpleNamespace(
                    stdout="[3.0]", stderr=RUST, returncode=0
                ),
            ),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            target = Path(tmp) / "quality"
            positions = Path(tmp) / "test.json"
            positions.write_text("[]")
            args = [
                "--runner",
                sys.executable,
                "--math",
                "winograd",
                "--save-quality",
                str(target),
                "--quality-locality",
                "1",
                "2.25",
                "0.93",
                "--quality-symmetry",
                "0.25",
                "0.875",
                "--positions",
                str(positions),
                "a",
                "b",
            ]
            with self.assertRaises(SystemExit):
                pair.main([*args, "--require-no-slower"])
            manifest = json.loads((target / "panels.json").read_text())
            self.assertEqual(manifest["budgets"], [8, 32, 128])
            self.assertEqual(manifest["policy_locality"], [1, 2.25, 0.93])
            self.assertEqual(manifest["value_symmetry"], [0.25, 0.875])
            for row, name in zip(manifest["panels"], ["a", "b"], strict=True):
                self.assertEqual(row["record"], str(Path(name).resolve()))
                self.assertEqual(row["positions"], str(positions))
                for key, values in [
                    ("candidate", [[3.0]]),
                    ("reference", [[1.0], [2.0]]),
                ]:
                    self.assertEqual(
                        [json.loads((target / p).read_text()) for p in row[key]], values
                    )
            with self.assertRaises(SystemExit):
                pair.main(args)
