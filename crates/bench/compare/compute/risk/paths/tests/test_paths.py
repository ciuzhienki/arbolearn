"""Offline smoke and gate checks without any experiment records."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import decode, diagnose, interval, sign, upper
from run import archive, build


class Tests(unittest.TestCase):
    def test_closure(self):
        self.assertEqual(diagnose("1" * 18), (False, False, False))
        self.assertEqual(diagnose("2" * 18), (True, True, True))
        self.assertEqual(diagnose("1" * 17 + "2"), (True, True, False))

    def test_gates(self):
        self.assertEqual(sign(4, 0), 0.0625)
        self.assertEqual(sign(3, 2), 0.5)
        self.assertAlmostEqual(upper(0, 1024), 1 - 0.025 ** (1 / 1024))
        self.assertGreater(upper(1, 1024), 0.005)
        self.assertEqual(interval([2] * 10), (2, 2, 2))

    def test_rust(self):
        with TemporaryDirectory() as d:
            exe = build(Path(d), True)
            subprocess.run([exe, "--test-threads=1", "model::planner"], check=True)
            with self.assertRaises(ValueError):
                archive(Path(d))

    def test_charge_and_corruption(self):
        with TemporaryDirectory() as d:
            exe = build(Path(d))
            cmd = [exe, "123", "1", "02"]
            raw = subprocess.check_output([*cmd, "generate"])
            rows, banks = decode(raw, 1, "02")
            self.assertEqual(rows[4, "U"][0].calls, 333)
            self.assertEqual(rows[2, "A"][4].calls, 135)
            self.assertEqual(
                raw, subprocess.check_output([*cmd, "replay"], input=banks)
            )
            with self.assertRaises(ValueError):
                decode(raw.replace(b" 333 ", b" 334 ", 1), 1, "02")


if __name__ == "__main__":
    unittest.main()
