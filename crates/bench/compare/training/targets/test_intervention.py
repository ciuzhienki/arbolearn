"""Offline regression cases for the graph controls and exact word comparisons."""
# usage: python3 -BS test_intervention.py

import copy
import tempfile
import unittest
from pathlib import Path

from independent import values
from intervened import loss_step
from projected import read
from receipts import digest


def sample():
    data = {"losses": [0.5, -0.0], "values": [[2.0]]}
    return {
        "header": {
            "backend": "gpu",
            "build": {"cube_lt": True},
            "weights": [1.0],
            "problem": {"spec": {"steps": 2}},
        },
        "fit": copy.deepcopy(data),
        "warmup": copy.deepcopy(data),
        "warm": copy.deepcopy(data),
        "extra": [copy.deepcopy(data)],
        "model": {"weights": [0.0]},
        "quality": {"choice": 0},
    }


class Diagnostics(unittest.TestCase):
    def test_signed_zero(self):
        a = sample()
        b = sample()
        self.assertEqual(values(a), values(b))
        self.assertIsNone(loss_step(a, b))
        for output in (b["fit"], b["warmup"], b["warm"], *b["extra"]):
            output["losses"][1] = 0.0
        self.assertNotEqual(values(a), values(b))
        self.assertEqual(loss_step(a, b), 1)
        b = sample()
        b["model"]["weights"][0] = -0.0
        self.assertNotEqual(values(a), values(b))
        self.assertIsNone(loss_step(a, b))

    def test_changed_repetition(self):
        b = sample()
        b["extra"][0]["values"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "repeat"):
            values(b)

    def test_first_projection_difference(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "case.err"
            first = "projection 0 2 0 4 1 2 joined 1 0.5 3 1056964608 0\n"
            path.write_text(first)
            self.assertEqual(read(path)[0, 1, "joined"][4:7], (1, 0.5, 3))
            path.write_text(first + first)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read(path)
            path.write_text(first.replace(" 3 ", " 4 "))
            with self.assertRaisesRegex(ValueError, "first"):
                read(path)

    def test_archived_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a = root / "a"
            a.write_bytes(b"log")
            before = digest(root)
            a.rename(root / "b")
            self.assertNotEqual(before, digest(root))
            a.write_bytes(b"log")
            self.assertNotEqual(before, digest(root))


if __name__ == "__main__":
    unittest.main()
