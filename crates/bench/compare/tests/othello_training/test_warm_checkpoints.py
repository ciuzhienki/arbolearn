"""The optional JAX replay exports individual warm runs in input order."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import replay


class WarmCheckpoints(unittest.TestCase):
    def test_distinct_files_survive_and_sort_in_repeat_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "weights"
            args = ["record", "--device", "gpu", "--export-warm", str(directory)]
            self.assertEqual(replay.parse_args(args).export_warm, directory)
            expected = [[0.0, i + 0.25] for i in range(12)]
            replay.write_warm(directory, iter(expected))
            names = sorted(directory.glob("*.json"))
            self.assertEqual(
                [replay.parse_weights(path.read_text()) for path in names], expected
            )
            with self.assertRaises(FileExistsError):
                replay.write_warm(directory, [[42.0]])
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                replay.parse_args(args)

    def test_excludes_other_backends_and_conflicting_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "weights"
            args = ["record", "--export-warm", str(directory)]
            conflict = str(directory / "first.json")
            for flags in (
                ["--device", "numpy"],
                ["--device", "rust"],
                ["--device", "cpu", "--export", str(directory)],
                ["--device", "gpu", "--export-first", conflict],
            ):
                with (
                    self.subTest(flags=flags),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    replay.parse_args(args + flags)
            self.assertFalse(directory.exists())


if __name__ == "__main__":
    unittest.main()
