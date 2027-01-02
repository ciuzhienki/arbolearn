"""Test the Rust refit mode of the replay CLI with a stand-in runner."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

COMPARE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(COMPARE / "training"))

import replay

# Record the arguments, then answer like the Rust binary.
RUNNER = """#!{python}
import json
import sys
from pathlib import Path

Path(__file__).with_name("argv.json").write_text(json.dumps(sys.argv[1:]))
print("fit_ms=1.5", file=sys.stderr)
sys.stdout.write({output!r})
sys.exit({status})
"""


class RefitTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.record = self.folder / "training.json"
        self.record.write_text("{}\n")
        self.export = self.folder / "weights.json"
        self.runner = self.folder / "othello"
        self.write_runner("[0.5, -1e-3, 2]\n")

    def write_runner(self, output, status=0):
        self.runner.write_text(
            RUNNER.format(python=sys.executable, output=output, status=status)
        )
        self.runner.chmod(0o755)

    def refit(self, *options, runner=None):
        """Run the script from the test folder, where importing an array library fails."""
        stubs = self.folder / "stubs"
        stubs.mkdir(exist_ok=True)
        for name in ("jax", "numpy", "pgx"):
            (stubs / f"{name}.py").write_text(f"raise RuntimeError('{name} loaded')\n")
        script = str(COMPARE / "training" / "replay.py")
        command = [sys.executable, script, self.record.name, "--device", "rust"]
        return subprocess.run(
            [*command, "--runner", runner or str(self.runner), *options],
            cwd=self.folder,
            env={**os.environ, "PYTHONPATH": str(stubs)},
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_usage_error(self, message, *options):
        with (
            contextlib.redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit) as caught,
        ):
            replay.parse_args([str(self.record), *options])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, err.getvalue())

    def test_defaults_are_left_to_the_runner(self):
        # A bare name means a file in the current directory, never a PATH lookup.
        result = self.refit(runner=self.runner.name)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["device=rust", "weights=3"])
        self.assertIn("fit_ms=1.5", result.stderr)
        self.assertFalse(self.export.exists())
        command, record = json.loads((self.folder / "argv.json").read_text())
        self.assertEqual(command, "--refit-training")
        self.assertTrue(Path(record).is_absolute() and self.record.samefile(record))

    def test_options_and_export(self):
        options = ["--backend", "packed", "--repeat", "2"]
        options += ["--math", "tf32-auto", "--require-exact"]
        result = self.refit(*options, "--export", str(self.export))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"export={self.export}", result.stdout.splitlines())
        self.assertEqual(json.loads(self.export.read_text()), [0.5, -0.001, 2.0])
        arguments = json.loads((self.folder / "argv.json").read_text())
        self.assertEqual(arguments[2:], options)

    def test_mixed_refit_and_derivative_exports(self):
        flags = [
            "--target-temperature",
            "0.55",
            "--target-optimality",
            "0.25",
            "--root-value-weight",
            "0.1",
            "--root-value-epsilon",
            "0.6",
        ]
        result = self.refit(*flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.folder / "argv.json").read_text())[2:], flags)
        jax = ["--device", "cpu"]
        for name, amount in (
            ("weight", "nan"),
            ("weight", "1e-60"),
            ("weight", "0.9999999999"),
            ("temperature", "0"),
            ("epsilon", "-0.1"),
        ):
            flag = f"--root-value-{name}"
            self.assert_usage_error(flag, *jax, flag, amount)
        for args in (
            ["--root-value-target", "policy"],
            ["--root-value-epsilon", "0.0"],
        ):
            fit = self.refit(*args)
            self.assertEqual(fit.returncode, 0, fit.stderr)
            self.assertEqual(
                json.loads((self.folder / "argv.json").read_text())[2:], args
            )
        for args in ([], ["--target-temperature", "1"]):
            self.assert_usage_error(
                "--target-optimality", *jax, *args, "--target-optimality", "1.1"
            )
        self.assert_usage_error(
            "--target-temperature", *jax, "--target-optimality", "0"
        )
        self.assert_usage_error(
            "overwrite the input", *jax, "--export-gradient", str(self.record)
        )
        self.assert_usage_error(
            "overwrite the --export-first",
            *jax,
            "--export-gradient",
            str(self.export),
            "--export-first",
            str(self.export),
        )

    def test_only_the_second_fit_can_use_smooth_policy_targets(self):
        rust = ["--device", "rust", "--runner", str(self.runner)]
        jax = ["--device", "gpu"]
        for flag, value in (
            ("--target-epsilon", "0.0"),
            ("--target-temperature", "0.55"),
        ):
            result = self.refit(flag, value)
            self.assertEqual(result.returncode, 0, result.stderr)
            arguments = json.loads((self.folder / "argv.json").read_text())
            self.assertEqual(arguments[2:], [flag, value])
            args = replay.parse_args([str(self.record), *jax, flag, value])
            self.assertEqual(getattr(args, flag[2:].replace("-", "_")), float(value))
            self.assert_usage_error("second fit", "--device", "numpy", flag, value)
            self.assert_usage_error(
                "packed training", *rust, flag, value, "--require-exact"
            )
            self.assert_usage_error(
                "packed training", *rust, flag, value, "--backend", "burn"
            )
            # The Rust audit accepts the same changed objective.
            checked = replay.parse_args(
                [
                    str(self.record),
                    *jax,
                    flag,
                    value,
                    "--export-first",
                    str(self.export),
                ]
            )
            self.assertEqual(checked.export_first, self.export)
        for mode in [rust, jax]:
            self.assert_usage_error(
                "not allowed",
                *mode,
                "--target-temperature",
                "1",
                "--target-epsilon",
                "0",
            )
            for bad in ("-1", "1.1", "nan", "inf"):
                self.assert_usage_error("[0, 1]", *mode, "--target-epsilon", bad)
            for bad in ("-1", "0", "nan", "inf"):
                self.assert_usage_error("positive", *mode, "--target-temperature", bad)

    def test_shared_average_after_the_optimizer_step(self):
        self.assertEqual(
            replay.average_mask(6, 3, 2), (False, True, False, True, False, True)
        )
        self.assertEqual(replay.average_mask(3, 1, 9), (False, False, True))
        for args in [(4, 3, 2), (0, 1, 1), (1, 0, 1), (1, 1, 0)]:
            with self.assertRaises(ValueError):
                replay.average_mask(*args)
        for device in ("cpu", "gpu"):
            opts = replay.parse_args(
                ["training.json", "--device", device, "--average", "3", "2"]
            )
            self.assertEqual(opts.average, [3, 2])
        self.assert_usage_error(
            "second fit", "--device", "numpy", "--average", "2", "1"
        )

    def test_rates_and_averaging_without_an_array_library(self):
        options = ["--cosine", "17", "0.0001", "--average", "3", "2"]
        result = self.refit(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = json.loads((self.folder / "argv.json").read_text())
        self.assertEqual(arguments[2:], options)

    def test_cosine_endpoints_and_invalid_combinations(self):
        rates = replay.cosine_rates(5, 3, 0.0001)
        self.assertEqual(rates[:3], (0.001,) * 3)
        self.assertEqual(rates[-1], 0.0001)
        self.assertAlmostEqual(rates[3], 0.00055)
        self.assertEqual(replay.cosine_rates(2, 2, 0.0001), (0.001, 0.0001))
        with self.assertRaises(ValueError):
            replay.cosine_rates(2, 3, 0.0001)
        rust = ["--device", "rust", "--runner", str(self.runner)]
        cosine = ["--cosine", "2", "0.0001"]
        self.assert_usage_error("needs a second fit", "--device", "numpy", *cosine)
        self.assert_usage_error("packed training", *rust, *cosine, "--require-exact")
        self.assert_usage_error("packed training", *rust, *cosine, "--backend", "burn")
        self.assert_usage_error("positive", *rust, "--average", "0", "1")
        for count, end in [("1", "0.001"), ("3", "0.1"), ("3", "NaN"), ("3", "1e-60")]:
            for mode in [rust, ["--device", "cpu"]]:
                self.assert_usage_error(
                    "invalid --cosine", *mode, "--cosine", count, end
                )

    def test_rounding_at_float32_endpoints(self):
        self.assertEqual(replay.refit_rates(7, 0.001, warmup=7)[0], 0.001 / 7)
        for peak in [0.0, 2**-150, 2**128 - 2**103, float("nan")]:
            with self.assertRaises(ValueError):
                replay.refit_rates(1, 0.001, peak)
        for n in [0, -1, 2 * sys.maxsize + 2]:
            with self.assertRaises(ValueError):
                replay.refit_rates(3, 0.001, warmup=n)
            self.assert_usage_error("positive", "--device", "gpu", "--warmup", str(n))
        self.assertEqual(replay.refit_rates(1, 0.001, 2**-149), (2**-149,))

    def test_linear_warmup_with_or_without_decay(self):
        rates = replay.refit_rates(7, 0.001, 0.002, 4, (2, 0.0003))
        self.assertEqual(rates, (0.0005, 0.001, 0.0015, 0.002, 0.002, 0.002, 0.0003))
        self.assertIsNone(replay.refit_rates(2, 0.001))
        self.assertEqual(replay.refit_rates(2, 0.001, 0.002), (0.002, 0.002))
        self.assertEqual(replay.refit_rates(2, 0.001, warmup=2), (0.0005, 0.001))
        with self.assertRaises(ValueError):
            replay.refit_rates(4, 0.001, warmup=3, cosine=(2, 0.001))
        options = [
            "--peak-rate",
            "0.002",
            "--policy-decay",
            "0.75",
            "--warmup",
            "17",
            "--cosine",
            "12",
            "0.0012",
        ]
        result = self.refit(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads((self.folder / "argv.json").read_text())[2:], options
        )
        for mode in [
            ["--device", "cpu"],
            ["--device", "rust", "--runner", str(self.runner)],
        ]:
            self.assert_usage_error("positive", *mode, "--warmup", "0")
            self.assert_usage_error(
                "float32", *mode, "--peak-rate", "1e-45", "--warmup", "10"
            )
            for rate in ("-0.1", "NaN", "inf", "1e60"):
                self.assert_usage_error("float32", *mode, "--peak-rate", rate)
                self.assert_usage_error("float32", *mode, "--policy-decay", rate)
        self.assert_usage_error(
            "second fit", "--device", "numpy", "--policy-decay", "1"
        )
        self.assert_usage_error(
            "second fit", "--device", "numpy", "--peak-rate", "0.002"
        )

    def test_failures_leave_the_export_alone(self):
        cases = [("[0.5]\n", 3, "status 3")]
        invalid = ("", "[]", "{}", "[NaN]", "[1e999]", "[true]", "[[0.5]]", "[0.5")
        cases += [(f"{text}\n", 0, "invalid weights") for text in invalid]
        cases.append(("[0.5]\n[0.5]\n", 0, "invalid weights"))
        self.export.write_text("kept")
        for output, status, message in cases:
            with self.subTest(output=output, status=status):
                self.write_runner(output, status)
                result = self.refit("--export", str(self.export))
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertEqual(self.export.read_text(), "kept")

    def test_runner_that_cannot_start(self):
        self.runner.chmod(0o644)
        result = self.refit()
        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot start the runner", result.stderr)

    def test_export_cannot_replace_the_input_or_runner(self):
        base = ["--device", "rust", "--runner", str(self.runner)]
        for name, path in (("input", self.record), ("runner", self.runner)):
            symlink = self.folder / f"{name}-symlink"
            symlink.symlink_to(path)
            hardlink = self.folder / f"{name}-hardlink"
            hardlink.hardlink_to(path)
            for target in (path, symlink, hardlink):
                with self.subTest(target=target.name):
                    self.assert_usage_error(
                        f"overwrite the {name}", *base, "--export", str(target)
                    )

    def test_first_update_needs_a_distinct_destination(self):
        for mode in ("rust", "numpy"):
            self.assert_usage_error(
                "needs a JAX fit", "--device", mode, "--export-first", str(self.export)
            )
        alias = self.folder / "alias"
        alias.hardlink_to(self.record)
        self.assert_usage_error(
            "overwrite the input", "--device", "gpu", "--export-first", str(alias)
        )
        self.assert_usage_error(
            "overwrite the final weights",
            "--device",
            "cpu",
            "--export-first",
            str(self.export),
            "--export",
            str(self.export),
        )

    def test_jax_comparison_options(self):
        for mode in ("numpy", "rust"):
            for flag in (
                "--combine",
                "--time-host",
                "--stepwise",
                "--time-loss",
                "--prebatch",
            ):
                self.assert_usage_error("require a JAX fit", "--device", mode, flag)
        opts = replay.parse_args(
            [str(self.record), "--device", "cpu", "--combine", "--time-host"]
        )
        self.assertTrue(opts.combine and opts.time_host)
        self.assert_usage_error(
            "not allowed", "--device", "gpu", "--time-host", "--time-loss"
        )

    def test_modes_reject_foreign_options(self):
        rust = ["--device", "rust"]
        self.assert_usage_error("needs --runner", *rust)
        self.assert_usage_error("needs --runner", *rust, "--runner", str(self.folder))
        rust += ["--runner", str(self.runner)]
        self.assert_usage_error("must be positive", *rust, "--repeat", "0")
        self.assert_usage_error(
            "packed CUDA", *rust, "--backend", "burn", "--math", "fma"
        )
        for flags in (
            ["--profile"],
            ["--adam-default"],
            ["--precision", "highest"],
            ["--precision", "default"],
        ):
            with self.subTest(flags=flags):
                self.assert_usage_error("need a JAX fit", *rust, *flags)
        foreign = (
            ["--runner", str(self.runner)],
            ["--backend", "burn"],
            ["--repeat", "0"],
            ["--math", "fma"],
            ["--require-exact"],
        )
        for device in ("cpu", "gpu", "numpy"):
            for flags in foreign:
                with self.subTest(device=device, flags=flags):
                    self.assert_usage_error(
                        "need --device rust", "--device", device, *flags
                    )


if __name__ == "__main__":
    unittest.main()
