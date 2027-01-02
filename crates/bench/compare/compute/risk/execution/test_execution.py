# usage: python3 -BS test_execution.py
"""Small deterministic checks without archived experiments."""

import math
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import clockwork
import quality
import study


class Checks(unittest.TestCase):
    def test_cutoffs(self):
        a, b = "3" * 18, "1" * 18
        self.assertEqual(study.desired(a, "G0", 0, 4), b)
        self.assertEqual(study.desired(a, "G6", 0, 0), a)
        self.assertEqual(study.desired(a, "G1", 1, 32), a)
        self.assertEqual(study.desired(a, "G1", 1, 31), b)
        self.assertEqual(study.desired(a, "L1", 1, 31), "1" * 15 + "333")

    def test_selection_excludes_middle_and_ties_favor_lower_index(self):
        scores = {k: ("", (1.0,)) for k in study.GRID}
        data = {
            (p, b, c): [(0, 0.1, scores)]
            for p in study.SELECT
            for b in (2, 3)
            for c in study.CAPS
        }
        chosen, _ = study.select(data)
        self.assertEqual(list(chosen.values()), [0] * 4)
        for p in study.SELECT:
            for c in study.CAPS:
                data[p, 4, c] = []
        self.assertEqual(study.select(data)[0], chosen)

    def test_sign_interval_and_tie_floor(self):
        for n, rank in ((12, 0), (72, 21), (288, 114)):
            a, b = clockwork.interval(list(range(n)))
            self.assertEqual((a, b), (rank, n - 1 - rank))
            tail = sum(math.comb(n, i) for i in range(a + 1))
            self.assertLessEqual(tail * 40 * 72, 2**n)
            self.assertGreater((tail + math.comb(n, a + 1)) * 40 * 72, 2**n)
        with self.assertRaises(ValueError):
            clockwork.interval(range(10))
        w = quality.SUPPORT[2][1]
        self.assertAlmostEqual(
            quality.lower([0.0] * (2 * quality.N), w), -0.010443113, places=8
        )

    def test_archive_is_required(self):
        with TemporaryDirectory() as d:
            outcome = subprocess.run(
                [sys.executable, "-BS", study.HERE / "review.py", "--records", d],
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(outcome.returncode, 0)
            self.assertIn(b"missing or extra record", outcome.stderr)


def smoke():
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        driver = study.build(work)
        trials = {"blind1": (55000, 2), "blind2": (56000, 2)}
        seeds = {"blind1": 1321, "blind2": 1512}
        choices = {(c, k): 3 for c in study.CAPS for k in "GL"}
        study.collect(driver, work, seeds, trials, choices)
        study.replay(work, work, trials, seeds, choices)
        for src in (work / "reuse/collect.rs", study.HERE / "timed.rs"):
            test = work / "tests"
            subprocess.run(
                [
                    *study.RUST,
                    "--extern",
                    f"arbolearn={work}/libarbolearn.rlib",
                    "--test",
                    src,
                    "-o",
                    test,
                ],
                check=True,
            )
            subprocess.run([test, "--test-threads=1"], check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:
        smoke()
    else:
        unittest.main()
