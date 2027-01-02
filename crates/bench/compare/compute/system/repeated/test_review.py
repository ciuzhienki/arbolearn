"""No archive, compiler, or model needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis import LETTERS, gate
from reproduce import resolve
from review import manifest


class Controls(unittest.TestCase):
    def test_same_repeated_speed_cannot_excuse_slower_fallback(self):
        pairs = []
        for order in (LETTERS, LETTERS[::-1]):
            block = dict.fromkeys(order, 800)
            block.update(A=1_000, B=1_000)
            pairs.extend([block] * 7)
        times = {"cliff": pairs, "cliff_distinct": [dict.fromkeys(LETTERS, 1_000)] * 14}
        self.assertTrue(all(gate("cliff", times, "C").values()))
        for row in times["cliff_distinct"]:
            row["C"] = 1_051
        flags = gate("cliff", times, "C")
        self.assertEqual([k for k, v in flags.items() if not v], ["distinct"])

    def test_bad_metadata_fails(self):
        with self.assertRaises(ValueError):
            resolve(['{"reason":"build-finished","success":true}'])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lock = root / "manifest"
            lock.write_text("0" * 64 + "  example\n")
            with self.assertRaises(FileNotFoundError):
                manifest(root, lock)
            (root / "example").write_text("modified\n")
            with self.assertRaises(ValueError):
                manifest(root, lock)


if __name__ == "__main__":
    unittest.main()
