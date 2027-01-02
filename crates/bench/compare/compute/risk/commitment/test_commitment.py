# usage: python3 -BS test_commitment.py
"""Check execution, inference, and corruption handling without any archives."""

import lzma
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from results import evaluate, lower, price, widths
from trial import build, runner
from verify import execution, replay


def smoke():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        records = root / "records"
        panels, seeds = {"blind1": (32000, 3)}, {"blind1": 3333}
        runner.collect(build(root), records, seeds, panels)
        replay(records, root, seeds, panels)
        with lzma.open(records / "blind1.csv.xz") as stream:
            raw = stream.read()
        for name in (b"Force", b"Interrupt"):
            before, mark, after = raw.partition(b"policy," + name + b",")
            if not mark:
                raise ValueError("missing policy")
            corrupt = before + mark + b"9" + after[1:]
            rejection = subprocess.run(
                [root / "verify", "48"], input=corrupt, capture_output=True, check=False
            )
            if rejection.returncode == 0 or b"assertion" not in rejection.stderr:
                raise ValueError("expected altered table to fail")
    print("Checked 48 policies and rejected altered Force and Interrupt tables.")


class TestCommitment(unittest.TestCase):
    def test_skill_exposure_at_reset_and_after_a_fast_prefix(self):
        fall = (-460, 0, 1, 3)
        self.assertEqual(execution("3" * 18, 1, fall), (4, 60, 4, 1, 0, 0, 4))
        at_fall = "1" * 15 + "333"
        self.assertEqual(execution(at_fall, 1, fall), (64, 0, 4, 1, 0, 4, 0))
        self.assertEqual(execution("1" * 18, 1, fall), (64, 0, 0, 0, 4, 0, 0))
        waiting = (-64, 0, 0, 0)
        self.assertEqual(execution("2" + "3" * 17, 0, waiting), (64, 0, 0, 0, 0, 0, 0))

    def test_signs_and_price(self):
        self.assertEqual(price(5, 2), ("below", 2.5))
        self.assertEqual(price(-3, -2), ("above", 1.5))
        self.assertEqual(price(-1, 1), ("never", "NA"))
        self.assertEqual(price(4, -1), ("always", "NA"))
        self.assertEqual(price(0, 0), ("tie", "NA"))
        self.assertEqual(price(0, 1), ("zero_tie", 0.0))
        self.assertEqual(price(0, -1), ("above", 0.0))

    def test_finite_bounds_and_uninformative_panels(self):
        self.assertAlmostEqual(widths(0.02)[0], 0.058808)
        self.assertEqual(lower([-1, 1], 1), -1)
        self.assertAlmostEqual(lower([0] * 6144, 1), 0.025 ** (1 / 6144) - 1)
        with self.assertRaises(ValueError):
            lower([0, 2], 1)
        with self.assertRaises(ValueError):
            lower([], 1)
        x = (-24, 1, 0, 0, 1, 0)
        with patch("results.resample", return_value=[(0, 0, 0)] * 7):
            for band in (2, 3):
                row = evaluate(None, [(x, x)] * 6144, band, 96, [])
                self.assertEqual(row[-1], "insufficient")

    def test_joint_checks_and_direction(self):
        def repeated(left, right, band):
            effects = [left[k] - right[k] for k in (2, 0, 1, 4, 5, 3, 0)]
            bootstrap = [(d, d, d) for d in effects]
            with patch("results.resample", return_value=bootstrap):
                return evaluate(None, [(left, right)] * 6144, band, 96, [])

        primitive = (-24, 1, 0, 0, 1, 0)
        suffix = (-30, 1, 0.03, 0, 1.03, 0)
        passing = repeated(primitive, suffix, 3)
        self.assertEqual(passing[-1], "pass")
        self.assertEqual(passing[-3], "within")
        self.assertEqual(repeated(suffix, primitive, 2)[-1], "blocked")
        low_gain = (-29.99, 1, 0.029, 0, 1.029, 0)
        self.assertEqual(repeated(low_gain, suffix, 3)[-1], "unproven")


if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:
        smoke()
    else:
        unittest.main()
