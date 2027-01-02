"""Round-trip archived reports under both exit contracts without starting workers."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import archive

CPU = Path(__file__).with_name("cpu.jsonl")


def run(*args):
    with (
        patch.object(sys, "argv", ["archive.py", *map(str, args)]),
        redirect_stdout(io.StringIO()),
    ):
        archive.main()


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "raw"

    def test_legacy_round_trip_and_strict_rejection(self):
        run(CPU, "--extract", self.raw)
        data = CPU.read_bytes()
        header = json.loads(data.partition(b"\n")[0])
        (self.raw / "hashes").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in header["hashes"].items())
        )
        run(CPU, "--raw", self.raw)
        packed = self.root / "legacy.jsonl"
        with self.assertRaisesRegex(ValueError, "wrong exit"):
            run(packed, "--pack", self.raw)
        self.assertFalse(packed.exists())
        run(packed, "--pack", self.raw, "--legacy-exit")
        self.assertEqual(packed.read_bytes(), data)

    def test_strict_keeps_long_failures_and_rejects_mixed_codes(self):
        run(CPU, "--extract", self.raw)
        packed = self.root / "strict.jsonl"
        for mode in ("group", "step"):
            (self.raw / f"ce-wide-{mode}.exit").write_text("1\n")
        with self.assertRaisesRegex(ValueError, "wrong exit"):
            run(packed, "--pack", self.raw, "--legacy-exit")
        run(packed, "--pack", self.raw)
        output = self.root / "restored"
        run(packed, "--raw", self.raw, "--extract", output)
        for path in self.raw.iterdir():
            self.assertEqual((output / path.name).read_bytes(), path.read_bytes())
        rows = packed.read_bytes().splitlines()
        header = json.loads(rows[0])
        self.assertEqual(header["format"], "supervised-pairs-v2")
        self.assertEqual(header["exit_checks"], ["matched", "trajectory_match"])
        # Recompute the verdict even if a file has been edited after packing.
        records = list(map(json.loads, rows))
        failure = next(r for r in records if r.get("case") == "ce-wide-step")
        self.assertEqual(failure["exit"], 1)
        failure["exit"] = 0
        with self.assertRaisesRegex(ValueError, "ce-wide-step .*wrong exit"):
            archive.restore(iter(records))

    def test_legacy_flag_cannot_override_the_reader(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
            run(CPU, "--legacy-exit")
        self.assertEqual(failure.exception.code, 2)

    def test_execution_error_is_not_a_numerical_verdict(self):
        self.raw.mkdir()
        (self.raw / "seed-41.json").write_text("{}\n")
        (self.raw / "seed-41.exit").write_text("2\n")
        for flags in ([], ["--legacy-exit"]):
            with self.assertRaisesRegex(ValueError, "seed-41 failed to complete"):
                run(self.root / "invalid.jsonl", "--pack", self.raw, *flags)

    def test_reader_requires_the_declared_exit_contract(self):
        header = {"format": "supervised-pairs-v2", "cases": ["a"]}
        for invalid in (
            {"cases": ["a"]},
            header,
            header | {"exit_checks": ["matched"]},
            header | {"format": "supervised-pairs-v1", "exit_checks": ["matched"]},
            header | {"format": "unknown"},
        ):
            with self.subTest(header=invalid), self.assertRaises(ValueError):
                archive.restore(iter([invalid]))


if __name__ == "__main__":
    unittest.main()
