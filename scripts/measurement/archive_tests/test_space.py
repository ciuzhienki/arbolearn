"""Count only metadata in small synthetic checkouts."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..space import space


class Space(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def file(self, path, size):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * size)
        return target

    def test_categories_nested_builds_and_hardlinks(self):
        files = [
            self.file("archives/lab/data/asset", 1),
            self.file("archives/lab/study/a", 2),
            self.file("dist/package", 3),
            self.file("bench/target/debug/probe", 4),
            self.file("archives/lab/alternate/CACHEDIR.TAG", 0),
            self.file("archives/lab/alternate/release/probe", 5),
            self.file("bench/.venv/interpreter", 6),
            self.file("archives/lab/custom/pyvenv.cfg", 7),
            self.file(".git/index", 8),
            self.file("README.md", 9),
        ]
        (self.root / "dist/second").hardlink_to(files[0])
        with patch.object(Path, "open", side_effect=AssertionError):
            report = space(self.root)
        self.assertTrue(report["complete"])
        self.assertEqual(report["skipped"]["hardlinks"], 1)
        self.assertEqual(report["total"]["files"], len(files))
        self.assertEqual(report["total"]["logical_bytes"], 45)
        if hasattr(os.stat_result, "st_blocks"):
            self.assertEqual(
                report["total"]["allocated_bytes"],
                sum(p.stat().st_blocks * 512 for p in files),
            )
        self.assertEqual(
            {key: row["logical_bytes"] for key, row in report["categories"].items()},
            {
                "cache": 1,
                "lab": 2,
                "dist": 3,
                "cargo_target": 9,
                "virtualenv": 13,
                "git": 8,
                "other": 9,
            },
        )

    def test_missing_directories_and_exact_free_space_threshold(self):
        with patch("shutil.disk_usage") as disk:
            disk.return_value.total = 2**30
            disk.return_value.free = 2**29
            self.assertTrue(space(self.root, min_free_gib=0.5)["enough_free"])
            self.assertFalse(space(self.root, min_free_gib=1)["enough_free"])
            for minimum in (-1, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    space(self.root, min_free_gib=minimum)
        self.assertFalse(list(self.root.iterdir()))

    def test_cli_reports_low_capacity_without_a_catalog(self):
        scripts = Path(__file__).resolve().parents[2]
        cli = self.root / "scripts/measurements.py"
        cli.parent.mkdir()
        shutil.copyfile(scripts / cli.name, cli)
        result = subprocess.run(
            [sys.executable, "-BS", cli, "space", "--min-free-gib", "1e15"],
            cwd=self.root,
            env=dict(os.environ, PYTHONPATH=str(scripts)),
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["enough_free"])
        self.assertTrue(report["complete"])
        self.assertEqual(report["total"]["files"], 1)

    def test_skip_links_and_mounts_and_expose_partial_results(self):
        self.file("good", 1)
        self.file("mnt/file", 3)
        self.file("private/file", 5)
        (self.root / "loop").symlink_to(self.root, target_is_directory=True)
        (self.root / "link").symlink_to("good")
        scan = os.scandir

        def limited(path):
            if Path(path).name == "private":
                raise PermissionError("blocked")
            return scan(path)

        with (
            patch("os.scandir", limited),
            patch("os.path.ismount", side_effect=lambda path: Path(path).name == "mnt"),
        ):
            report = space(self.root)
        self.assertFalse(report["complete"])
        self.assertEqual(report["total"]["logical_bytes"], 1)
        self.assertEqual(report["skipped"]["symlinks"], 2)
        self.assertEqual(report["skipped"]["mounts"], 1)
        self.assertEqual(report["errors"][0]["path"], "private")

    def test_optional_extent_report_is_separate_and_checked(self):
        self.file("data", 1)
        with patch("subprocess.run") as run:
            self.assertIsNone(space(self.root)["btrfs"])
            run.assert_not_called()
            run.return_value = subprocess.CompletedProcess(
                [], 0, "Total Exclusive Set shared Filename\n4096 1024 2048 .\n", ""
            )
            result = space(self.root, btrfs=True)
            self.assertEqual(
                run.call_args.args[0], ["btrfs", "filesystem", "du", "--raw", "-s", "."]
            )
            self.assertEqual(run.call_args.kwargs["cwd"], self.root)
            self.assertEqual(result["total"]["logical_bytes"], 1)
            self.assertEqual(result["btrfs"]["unique_extent_bytes"], 3072)
            run.return_value.stdout = "malformed"
            self.assertFalse(space(self.root, btrfs=True)["complete"])
            run.side_effect = FileNotFoundError("btrfs")
            self.assertFalse(space(self.root, btrfs=True)["complete"])
