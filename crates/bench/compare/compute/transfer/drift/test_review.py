# usage: python3 -BS test_review.py [--worker PATH]
"""Offline checks of feedback boundaries, exact integration, and risk tests."""

import hashlib
import io
import subprocess
import sys
import unittest

from collect import HERE, PRELIM, ranges
from model import (
    SCHEDULES,
    Batch,
    Draw,
    allocation,
    observations,
    score,
    series,
    share,
    votes,
)
from report import assess, select, upper
from review import expect


def smoke(worker):
    """Exercise both guess biases and all schedules without a stored data file."""
    proc = subprocess.run(
        [worker, "901", "2", "blind"], check=True, capture_output=True
    )
    records = io.BytesIO(proc.stdout)
    for seed in (901, 902):
        for law in SCHEDULES:
            list(series(seed, law, records.readline))
    if records.read():
        raise ValueError("unexpected synthetic rows")
    print("Rebuilt both synthetic streams under all schedules")


class DriftTests(unittest.TestCase):
    def test_commitments_and_order(self):
        raw = [bytes([k]) * 32 for k in (1, 2)]
        rows = [s + "\t" + b.hex() for s, b in zip("ab", raw, strict=True)]
        text = " ".join(
            f"{s} uses `{hashlib.sha256(b).hexdigest()}`"
            for s, b in zip("AB", raw, strict=True)
        )
        self.assertEqual(len(ranges("\n".join(rows), text)), 4)
        with self.assertRaises(ValueError):
            ranges("\n".join(reversed(rows)), text)
        with self.assertRaises(ValueError):
            expect(HERE, PRELIM)

    def test_legal_observations(self):
        self.assertEqual(set(observations(Draw(0), 100, 0, 100)), {(1, 7, 0)})
        self.assertEqual(set(observations(Draw(1), 0, 100, 0)), {(0, 7, 1)})
        with self.assertRaises(ValueError):
            next(series(901, "sudden", lambda: b"wrong\n"))

    def test_exact_scoring(self):
        votes = (0,) * 170
        events = ((0, 0, 0),) * 8
        actual, observed = score(votes, (0, 0, 0), events, 0, 0, 100)
        self.assertEqual(actual, observed)
        self.assertEqual(actual[:4], (1, 23 / 32, 0, 0))
        self.assertEqual(actual[4:], (1, 1))
        actual, observed = score(votes, (0, 0, 0), events, 100, 100, 100)
        self.assertEqual(actual[:4], (0, 0, 0, 7 / 32))
        self.assertNotEqual(actual, observed)

    def test_fixed_prior_and_frozen_batch_loss(self):
        self.assertEqual(allocation([], []), (6,) * 15 + (4,) * 5 + (6,))
        bits = [0] * 24 + [1] * 8
        loss = [[0, 1, 2, 3, 4]] * 3 + [[4, 3, 2, 1, 0]]
        result = allocation(bits, loss)
        self.assertEqual(result[15:20], (4, 4, 0, 0, 0))
        self.assertEqual(result[10:15], (2, 2, 6, 6, 6))
        self.assertEqual(share(7 / 16), 4)
        self.assertEqual(select([1, 1 + 1e-13, 0]), 0)

    def test_budgets_and_validation_boundary(self):
        with self.assertRaises(ValueError):
            votes([32, 0, 0, 0, 0, 0, 0, 0])
        prefixes = votes([16, 24, 32, 40, 48, 64, 80, 96])
        b = Batch((), (prefixes, prefixes), (1, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0))
        for n in (128, 256):
            self.assertEqual(b.values(n)[5], 0.5)
            self.assertEqual(b.values(n, validation=True)[5], 0)

    def test_joint_gates(self):
        self.assertLess(upper(5), 0.05)
        self.assertGreater(upper(6), 0.05)
        self.assertAlmostEqual((1 - upper(0)) ** 384, 0.025 / 180)
        key = ("stable", 128, "old", "equal")
        tied = [[0] * 8] * 768
        self.assertEqual(assess(key, tied)[2], (False, True, True))
        one_panel = [[0] * 8] * 384 + [[1] * 8] * 384
        self.assertFalse(assess(key, one_panel)[2][0])
        boundary = [[-1 / 32] + [1 / 32] * 7] * 768
        self.assertTrue(assess(key, boundary)[2][2])
        boundary[0] = [-0.04] + [0.04] * 7
        _, risk, _ = assess(key, boundary)
        self.assertEqual(risk.split("\t")[4:6], ["1", "0"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        smoke(sys.argv[2])
    else:
        unittest.main()
