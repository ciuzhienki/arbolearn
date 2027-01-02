"""Verify native control package selection, isolation, and file identity."""

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

BENCH = Path(__file__).resolve().parents[4] / "crates/device/bench"
sys.path.insert(0, str(BENCH))

import _isolated
from _regression.workloads import CASES
from regression import measure, parse_args


class NativeRevisions(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.previous = self.root / "previous"
        package = self.previous / "arbolearn_native"
        package.mkdir(parents=True)
        self.wrapper = package / "__init__.py"
        self.wrapper.touch()
        self.old = package / "_native.abi3.so"
        self.old.write_bytes(b"same build")
        self.args = parse_args(
            [
                "--native-only",
                "--against-native",
                str(self.previous),
                "--blocks",
                "1",
                "--repeat",
                "2",
            ]
        )

    def fake_package(self, binary, wrapper=None):
        return SimpleNamespace(
            __file__=str(wrapper or self.wrapper),
            _native=SimpleNamespace(__file__=str(binary)),
        )

    def loaded(self, binary, previous=None, wrapper=None):
        package = self.fake_package(binary, wrapper)
        with patch.dict(sys.modules, arbolearn_native=package):
            return _isolated._loaded_extension(previous)

    def test_actual_worker_sends_the_loaded_path_only_during_warmup(self):
        case = Mock()
        case.build.return_value = lambda: np.ones(1)
        pipe = Mock()
        pipe.recv.return_value = 0
        package = self.fake_package(self.old)
        with (
            patch.dict(sys.modules, arbolearn_native=package),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(_isolated, "peak_mib", return_value=1.0),
        ):
            _isolated.measure(pipe, "rust", case, None, 41, 1, self.previous)
        self.assertEqual(
            pipe.send.call_args_list[0].args[0], (True, self.old.resolve())
        )
        info, _ = pipe.send.call_args.args[0]
        self.assertIn("extension_sha256", info)
        self.assertNotIn(str(self.root), json.dumps(info))

    def test_reject_the_same_extension_before_timing_including_aliases(self):
        linked = self.root / "alias.so"
        linked.symlink_to(self.old)
        hard = self.root / "same.so"
        hard.hardlink_to(self.old)
        directory = self.root / "alias"
        directory.symlink_to(self.previous, target_is_directory=True)
        for path in (
            self.old,
            linked,
            hard,
            directory / "arbolearn_native" / self.old.name,
        ):
            current = _isolated._Worker(Mock(), self.loaded(path))
            control = _isolated._Worker(Mock(), self.loaded(self.old, directory))
            with (
                self.subTest(path=path),
                patch(
                    "regression.worker",
                    side_effect=map(contextlib.nullcontext, [current, control]),
                ),
                self.assertRaisesRegex(ValueError, "same native extension"),
            ):
                measure(CASES["one"], self.args)
            current.connection.send.assert_not_called()
            control.connection.send.assert_not_called()

    def test_distinct_installs_of_the_same_build_are_valid(self):
        # Both wheels can live below the same directory. Their ABI tags, package layouts and contents cannot identify the loaded file.
        current = self.previous / "venv" / "arbolearn_native" / "_native.cpython-312.so"
        current.parent.mkdir(parents=True)
        current.write_bytes(self.old.read_bytes())
        case = CASES["one"]
        expected = _isolated.fields(case.build("numpy", None, self.args.seed)())
        calls = [
            _isolated._Worker(Mock(), self.loaded(current)),
            _isolated._Worker(Mock(), self.loaded(self.old, self.previous)),
        ]
        for call in calls:
            call.connection.recv.side_effect = [[1, 2], ({"peak_mib": 1}, expected)]
        with patch("regression.worker", side_effect=map(contextlib.nullcontext, calls)):
            report = measure(case, self.args)
            self.assertIn("previous", report)
            self.assertEqual(report["control_identical"], {"value": True})

    def test_previous_wheel_can_link_an_extension_but_cannot_load_another(self):
        other = self.root / "external.so"
        other.touch()
        link = self.old.with_name("_native.link.so")
        link.symlink_to(other)
        self.assertEqual(self.loaded(link, self.previous), other.resolve())
        with self.assertRaisesRegex(RuntimeError, "wrong extension"):
            self.loaded(other, self.previous)
        outside_package = self.previous / other.name
        outside_package.touch()
        with self.assertRaisesRegex(RuntimeError, "wrong extension"):
            self.loaded(outside_package, self.previous)

    def test_previous_wheel_rejects_a_wrapper_from_another_install(self):
        wrapper = self.root / "__init__.py"
        wrapper.touch()
        with self.assertRaisesRegex(RuntimeError, "wrong package"):
            self.loaded(self.old, self.previous, wrapper)


class RevisionProcesses(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.current = self.root / "current"
        self.previous = self.root / "previous"
        self.wrapper = "from . import _native\nroot_values = _native.root_values\n"
        self.active = self.install(self.current, "arbolearn_native")

    def install(self, root, name, extra=""):
        package = root / name
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(self.wrapper + extra)
        binary = package / "_native.py"
        result = "values" if root == self.current else "np.nextafter(values, np.inf)"
        binary.write_text(
            "import numpy as np\n"
            f"# {root.name} {name}\n"
            "def root_values(q, *, eligible, **options):\n"
            "    values = np.max(np.where(eligible, q, -np.inf), axis=1)\n"
            f"    return {result}\n"
        )
        return binary

    def run_revision(self):
        output = self.root / "report.json"
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(BENCH / "regression.py"),
                "--native-only",
                "--against-native",
                str(self.previous),
                "--case",
                "one",
                "--blocks",
                "1",
                "--repeat",
                "1",
                "--warmup",
                "1",
                "--json",
                str(output),
            ],
            env={**os.environ, "PYTHONPATH": str(self.current)},
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        report = json.loads(output.read_bytes()) if result.returncode == 0 else None
        return result, report

    def test_workers_load_distinct_installs_with_either_control_package_name(self):
        for name in ("mcts_native", "arbolearn_native"):
            with self.subTest(name=name):
                self.previous = self.root / name
                control = self.install(self.previous, name)
                result, report = self.run_revision()
                self.assertEqual(result.returncode, 0, result.stderr)
                data = report["results"]["one"]
                for worker, path in (("rust", self.active), ("control", control)):
                    self.assertEqual(
                        data[worker]["extension_sha256"],
                        hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                self.assertEqual(data["control_identical"], {"value": False})
                self.assertGreater(data["control_error"]["value"], 0)
                self.assertNotIn(str(self.root), json.dumps(report))

    def test_a_control_directory_with_both_package_names_is_ambiguous(self):
        for name in ("arbolearn_native", "mcts_native"):
            self.install(self.previous, name)
        result, _ = self.run_revision()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("install exactly one", result.stderr)

    def test_control_worker_rejects_importing_from_both_packages(self):
        self.install(self.previous, "mcts_native", "import arbolearn_native\n")
        result, _ = self.run_revision()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("previous worker imported both native packages", result.stderr)

    def test_incomplete_legacy_install_cannot_use_the_current_package(self):
        self.install(self.previous, "mcts_native").unlink()
        result, _ = self.run_revision()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot import name '_native'", result.stderr)


if __name__ == "__main__":
    unittest.main()
