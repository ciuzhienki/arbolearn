# usage: python3 -BS test_account.py [--trace]
"""Check the post hoc evaluation and optionally instrument Rust's reward backup."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from account import HERE, ROOT, conditional, greedy, stage_means


def instrument(folder):
    source = (HERE / "game.rs").read_text()
    marker = "self.report = Some(r);"
    if source.count(marker) != 1:
        raise ValueError("changed report transition")
    hook = "LOG.with(|s|s.borrow_mut().push((self.h,self.secret,g,r)));"
    path = folder / "audit.rs"
    path.write_text(
        source.replace(marker, marker + "\n" + hook) + (HERE / "trace.rs").read_text()
    )
    return path


def trace():
    parent = ROOT / "archives/lab"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp)
        flags = ["rustc", "--edition", "2024"]
        subprocess.run(
            [
                *flags,
                "--crate-name",
                "arbolearn",
                "--crate-type",
                "rlib",
                "--cfg",
                'feature="search"',
                "--out-dir",
                folder,
                ROOT / "src/lib.rs",
            ],
            check=True,
        )
        subprocess.run(
            [
                *flags,
                "--test",
                "--extern",
                f"arbolearn={folder / 'libarbolearn.rlib'}",
                instrument(folder),
                "-o",
                folder / "trace",
            ],
            check=True,
        )
        subprocess.run([folder / "trace", "--test-threads=1"], check=True)


class CrossTests(unittest.TestCase):
    def test_known_paths(self):
        parts = conditional([0] * 170, (0, 100))
        self.assertEqual(stage_means(parts, 0, (0, 1)), (1, 1, 1, 1, 0, 1))
        self.assertEqual(stage_means(parts, 0, (1, 1)), (0, 0.875, 1, 1, 0, 23 / 32))

    def test_final_guess_is_public(self):
        for q in (25, 75):
            start, parts = greedy(56, 17, (q, 65))
            self.assertEqual(stage_means(parts, 0.85, start)[4], 0)
            mixed = conditional([4] * 170, (q, 65))
            self.assertAlmostEqual(stage_means(mixed, 0.85, start)[4], 0.5)


if __name__ == "__main__":
    if sys.argv[1:] == ["--trace"]:
        trace()
    else:
        unittest.main()
