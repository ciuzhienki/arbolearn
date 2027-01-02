"""Fail closed on duplicate draws, missing receipts, and altered records."""

import tempfile
import unittest
from pathlib import Path

import capture
import plan
import run


class Claims(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.keys = Path(scratch.name)
        self.out = self.keys / "results"
        self.out.mkdir()
        capture.save(self.out / "freeze.json", {"worker": "fixture"})

    def test_cannot_reroll_a_partial_timing(self):
        self.assertFalse(run.completed(self.keys, "dev-a", self.out))
        run.claim(self.keys, "dev-a", self.out)
        with self.assertRaises(FileExistsError):
            run.claim(self.keys, "dev-a", self.out)
        with self.assertRaises(FileNotFoundError):
            run.completed(self.keys, "dev-a", self.out)

    def test_resume_requires_whole_stage(self):
        run.claim(self.keys, "dev-a", self.out)
        d = self.out / "dev-a"
        d.mkdir()
        p = self.out / "shape/panels"
        p.mkdir(parents=True)
        capture.write(p / "dev-a.txt", b"root")
        capture.save(d / "verdict.json", {"result": "frozen"})
        capture.save(self.out / "dev-a.json", run.receipt(self.out, "dev-a"))
        capture.write(p / "validation.txt", b"later")
        self.assertTrue(run.completed(self.keys, "dev-a", self.out))
        (p / "dev-a.txt").write_bytes(b"drift")
        with self.assertRaises(ValueError):
            run.completed(self.keys, "dev-a", self.out)

    def test_stage_domain_and_commitment(self):
        secret = "af" * 32
        key = self.keys / "audit.seed"
        key.write_text(secret)
        with self.assertRaises(ValueError):
            run.open_key(self.keys, "audit")
        self.assertNotEqual(
            plan.binding("dev-a", secret), plan.binding("dev-b", secret)
        )
        with self.assertRaises(ValueError):
            plan.seeds("blind", secret)

    def test_missing_generator_fails_before_open(self):
        with self.assertRaisesRegex(ValueError, "generator"):
            run.collect(Path("none"), self.out, self.keys, self.keys / "missing", None)
        self.assertFalse((self.keys / "dev-a.used").exists())


if __name__ == "__main__":
    unittest.main()
