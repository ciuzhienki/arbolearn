"""Test the backend choice of device_bench with only the standard library."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "python/device_bench.py"
ECHO = "import json, sys\nprint(json.dumps(sys.argv[1:]))\n"
# Stands in for JAX and reports the environment at the time of its first import.
JAX = """import os, sys
names = "JAX_PLATFORMS", "XLA_PYTHON_CLIENT_PREALLOCATE"
sys.exit("stub " + " ".join(os.environ.get(name, "unset") for name in names))
"""
DEFAULTS = {"batch": 20, "budget": 800, "repeat": 5, "transform": "standardized"}


def expected(*extra, **changes):
    options = (DEFAULTS | changes).items()
    return [word for k, v in options for word in (f"--{k}", str(v))] + list(extra)


class DeviceBenchTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, source):
        path = self.root / name
        path.write_text(source)
        return str(path)

    def bench(self, *args, **extra):
        # -S hides installed packages, so any import of an optional library fails.
        dropped = ("PYTHONPATH", "JAX_PLATFORMS", "XLA_PYTHON_CLIENT_PREALLOCATE")
        env = {k: v for k, v in os.environ.items() if k not in dropped}
        return subprocess.run(
            [sys.executable, "-S", str(SCRIPT), *args],
            env=env | extra,
            check=False,
            capture_output=True,
            text=True,
        )

    def native(self, source, *args, device="cpu"):
        # Use Python as the runner. A script in the directory argument receives all remaining options.
        script = self.write("runner.py", source)
        options = ("--backend", "native", "--runner", sys.executable)
        return self.bench("timing", device, script, *options, *args)

    def test_p95_matches_rust_nearest_rank(self):
        p95 = runpy.run_path(str(SCRIPT))["p95"]
        self.assertEqual(p95([0, 4, 2]), 4)
        self.assertEqual(p95(range(20, 0, -1)), 19)
        self.assertEqual(p95(range(1, 22)), 20)

    def test_native_forwards_every_option(self):
        cases = (
            ("cpu", [], expected()),
            ("gpu", [], expected("--cuda", "0")),
            ("cpu", ["--batch", "3"], expected(batch=3)),
            ("cpu", ["--budget", "64"], expected(budget=64)),
            ("cpu", ["--repeat", "2"], expected(repeat=2)),
            ("cpu", ["--transform", "gumbel"], expected(transform="gumbel")),
            ("cpu", ["--rollout"], expected("--rollout")),
            ("cpu", ["--compare-slots"], expected("--compare-slots")),
            ("gpu", ["--compact"], expected("--compact", "--cuda", "0")),
            ("gpu", ["--two-passes"], expected("--two-passes", "--cuda", "0")),
            ("cpu", ["--memory"], expected("--memory")),
            ("cpu", ["--workers", "4"], expected("--workers", "4")),
            # The runner validates values, so a bad one reaches it unchanged.
            ("cpu", ["--batch", "0"], expected(batch=0)),
        )
        for device, args, command in cases:
            with self.subTest(device=device, args=args):
                result = self.native(ECHO, *args, device=device)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), command)

    def test_native_passes_the_directory_unchanged(self):
        result = self.native("import sys\nprint(sys.argv[0])\n")
        self.assertEqual(result.stdout.strip(), str(self.root / "runner.py"))

    def test_native_reports_a_failing_runner(self):
        killed = "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n"
        for source, code in (("raise SystemExit(7)\n", 7), (killed, 137)):
            with self.subTest(code=code):
                result = self.native(source)
                self.assertEqual(result.returncode, code)
                self.assertIn("failed with status", result.stderr)

    def test_native_reports_a_runner_that_cannot_start(self):
        missing = str(self.root / "missing")
        options = ("--backend", "native", "--runner", missing)
        result = self.bench("timing", "cpu", ".", *options)
        self.assertEqual(result.returncode, 1)
        self.assertIn("cannot start the native runner", result.stderr)
        self.assertIn(missing, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_rejects_options_of_the_other_backend(self):
        for args, message in (
            (["--backend", "native"], "needs --runner"),
            (["--runner", "othello"], "need --backend native"),
            (["--workers", "2"], "need --backend native"),
            (["--two-passes"], "needs --backend native"),
            (["--compare-slots"], "needs --backend native"),
            (["--compact"], "needs --backend native"),
        ):
            with self.subTest(args=args):
                result = self.bench("timing", "cpu", ".", *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)

    def test_help_needs_no_optional_library(self):
        result = self.bench("-h")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--runner", result.stdout)

    def test_jax_stays_the_default_and_loads_after_the_device_choice(self):
        self.write("jax.py", JAX)
        for args in ([], ["--backend", "jax"]):
            for device, seen in (
                ("cpu", "stub cpu unset"),
                ("gpu", "stub unset false"),
            ):
                with self.subTest(args=args, device=device):
                    result = self.bench(
                        "timing", device, ".", *args, PYTHONPATH=str(self.root)
                    )
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stderr.strip(), seen)


if __name__ == "__main__":
    unittest.main()
