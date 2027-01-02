"""Verify the registration boundary without a device or an actual capture."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import capture
import panels as p
import review


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(p, "HERE", self.folder))
        self.enterContext(patch.object(p, "sources", return_value=b"fixture"))
        self.enterContext(patch("capture.platform.machine", return_value="x86_64"))
        self.enterContext(
            patch("capture.secrets.token_hex", side_effect=["01" * 32, "02" * 32])
        )
        self.board = {
            "name": "RTX 2060",
            "memory.total": "6144",
            "driver_version": "test",
        }
        self.enterContext(patch.object(p.sensors, "board", return_value=self.board))
        self.measure = self.enterContext(
            patch("capture.measure", return_value=(b"test", "complete", 1))
        )
        self.args = SimpleNamespace(
            worker=self.folder / "worker",
            keys=self.folder / "keys",
            record=True,
            output=self.folder / "data",
        )
        self.args.worker.write_bytes(b"first")
        capture.freeze(self.args.keys, self.args.worker)
        self.keys = p.load(self.args.keys)

    def test_identity_before_launch(self):
        self.assertEqual(p.registration(self.keys)["binary"], p.sha(b"first"))
        self.args.worker.write_bytes(b"second")
        with self.assertRaisesRegex(ValueError, "worker or hardware"):
            capture.collect(self.args)
        self.args.worker.write_bytes(b"first")
        self.board["driver_version"] = "changed"
        with self.assertRaisesRegex(ValueError, "worker or hardware"):
            capture.collect(self.args)
        self.measure.assert_not_called()

    def test_original_and_repeat(self):
        capture.collect(self.args)
        record = p.load(self.args.output / "runtime.json")
        review.verify_session(record, self.keys, b"fixture")
        with self.assertRaisesRegex(ValueError, "worker or hardware"):
            altered = {**record, "binary": p.sha(b"changed")}
            review.verify_session(altered, self.keys, b"fixture")
        self.args.keys = None
        self.args.record = False
        self.args.output = self.folder / "repeat"
        self.args.worker.write_bytes(b"second")
        self.board["name"] = "another board"
        capture.collect(self.args)
        repeat = p.load(self.args.output / "runtime.json")
        self.assertNotIn("declared", repeat)
        self.assertEqual(repeat["board"]["name"], "another board")
        self.assertEqual(repeat["binary"], p.sha(b"second"))
        review.verify_session(repeat, self.keys, b"fixture", fresh=True)
        with self.assertRaisesRegex(ValueError, "run type"):
            review.verify_session(repeat, self.keys, b"fixture")

    def test_declared_settings(self):
        path = p.HERE / "commitments.json"
        locked = p.load(path)
        locked["declared"]["worker"]["target_features"] = []
        with (
            patch.object(p, "load", return_value=locked),
            self.assertRaisesRegex(ValueError, "registered settings"),
        ):
            p.registration(self.keys)


if __name__ == "__main__":
    unittest.main()
