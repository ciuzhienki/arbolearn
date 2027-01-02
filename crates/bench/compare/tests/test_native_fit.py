"""Check the neural benchmark entry point without importing JAX or NumPy."""

import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(SCRIPTS))
import neural_bench as bench


class NativeFit(unittest.TestCase):
    def test_one_call_fits_the_teacher_and_runs_the_entire_grid(self):
        args = bench.parse_args(
            [
                "gpu",
                "data with spaces",
                "--backend",
                "native",
                "--runner",
                "/opt/othello",
                "--batches",
                "8",
                "16",
                "--width",
                "12",
                "--holdout",
                "32",
                "--blocks",
                "3",
                "--epochs",
                "4",
                "--value-source",
                "roots",
                "--budget",
                "17",
                "--deep-budget",
                "31",
                "--max-depth",
                "1",
                "--max-depth",
                "0",
                "--distill",
                "--repeat",
                "2",
            ]
        )
        with patch.object(bench.subprocess, "run") as run:
            run.return_value.returncode = 0
            bench.run_native(args)
            run.assert_called_once_with(
                [
                    "/opt/othello",
                    "--fit-search",
                    "gpu",
                    str(Path("data with spaces") / "endgames-14.json"),
                    "32",
                    "12",
                    "3",
                    "4",
                    "roots",
                    "--distill",
                    "--batches",
                    "8,16",
                    "--budgets",
                    "17",
                    "--depths",
                    "1,0",
                    "--repeat",
                    "2",
                    "--deep-budget",
                    "31",
                ],
                check=False,
            )

    def test_defaults_and_invalid_combinations(self):
        base = ["cpu", "folder"]
        self.assertEqual(bench.parse_args(base).backend, "jax")
        for flags in (
            ["--runner", "x"],
            ["--backend", "native"],
            ["--backend", "native", "--runner", "x", "--paired"],
            ["--backend", "native", "--runner", "x", "--budget", "-1"],
        ):
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                bench.parse_args(base + flags)

    def test_missing_binary_and_runner_status_survive_the_frontend(self):
        args = bench.parse_args(
            ["cpu", "data", "--backend", "native", "--runner", "missing"]
        )
        with patch.object(bench.subprocess, "run") as run:
            for rc, expected in [(17, 17), (-9, 137)]:
                run.return_value.returncode = rc
                with self.assertRaises(SystemExit) as exc:
                    bench.run_native(args)
                self.assertEqual(exc.exception.code, expected)
            run.side_effect = FileNotFoundError("missing binary")
            with self.assertRaisesRegex(SystemExit, "missing binary"):
                bench.run_native(args)

    def test_help_and_native_dispatch_need_only_the_standard_library(self):
        for command, status, text in (
            (["--help"], 0, "--backend"),
            (
                [
                    "cpu",
                    ".",
                    "--backend",
                    "native",
                    "--runner",
                    "./missing-othello-binary",
                ],
                1,
                "cannot start",
            ),
        ):
            result = subprocess.run(
                [sys.executable, "-IS", str(SCRIPTS / "neural_bench.py"), *command],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertIn(text, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
