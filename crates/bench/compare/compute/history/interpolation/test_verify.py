"""Check the risk unit, interval calculation, and absence of remote data dependencies."""

import io
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import study
import verify


class VerifyTests(unittest.TestCase):
    def test_swap_uses_receiver_parameters_and_within_panel_indices(self):
        fits = [(0, [10, 11]), (1, [20, 21]), (1, [30, 31]), (0, [40, 41])]
        self.assertEqual(verify.swap(fits), [11, 20, 30, 41])
        self.assertEqual(verify.swap(fits * 512)[1022:1026], [30, 41, 11, 20])

    def test_selector_cannot_use_held_out_returns(self):
        job = study.records.Job("dispatch", 1, 7, 8, 54)
        table = [(0.0, 0.0)] * 90

        def decode(choice, reward, probe):
            payload = (
                study.CELL.pack(reward, 0) * 90
                + bytes([choice])
                + study.Q.pack(*([0.0] * 90))
                + bytes(24)
                + b"".join(
                    bytes(30)
                    + struct.pack("<d", 0.0)
                    + study.INSIDE.pack(*([j, probe, 0.0] * 24))
                    for j in range(7)
                )
            )
            return study.decode(io.BytesIO(payload), job, 336, 4, table)

        a, s = decode(4, 0.0, -1.0)
        b, t = decode(4, 0.0, 7.0)
        self.assertEqual((a, b), (4, 4))
        self.assertNotEqual(s[a].actions, t[b].actions)
        with self.assertRaisesRegex(ValueError, "selection"):
            decode(0, 0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "wrong training samples"):
            decode(4, 1.0, 1.0)

    def test_python_replay_without_rust(self):
        job = study.records.Job("reserve", 0, 3, 2, 54)
        with patch.object(study.shutil, "which", return_value=None):
            short, long = study.replay([job])
        self.assertEqual(len(short), 90)
        self.assertNotEqual(short, long)

    def test_risk_pair_counts_and_tail(self):
        self.assertEqual(verify.severe([-0.03, -0.04, 0.03, -0.025, 0.0, 0.0]), (3, 2))
        for n in (12, 42):
            for k in range(n):
                p = verify.upper(k, n)
                total = sum(
                    math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1)
                )
                self.assertAlmostEqual(total, verify.ALPHA)
        self.assertLess(verify.upper(1, 1024), 0.01)
        self.assertGreater(verify.upper(2, 1024), 0.01)

    def test_clusters_and_verdict(self):
        self.assertEqual(verify.clusters([0.0, 2.0, 2.0, 4.0]), [1.0, 3.0])
        self.assertEqual(
            verify.decide([0.001] * 1024, (0.001, 0.001), 0.0, 0.0)[-1], "gain"
        )
        self.assertEqual(
            verify.decide([0.001] * 1024, (0.001, 0.001), 0.01, 0.0)[-1], "forward_risk"
        )
        self.assertEqual(
            verify.decide([-0.001] * 1024, (-0.001, -0.001), 0.0, 0.0)[-1], "loss"
        )

    def test_no_silent_archive_skip(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "missing interpolation records"),
        ):
            verify.report(Path(tmp))


if __name__ == "__main__":
    unittest.main()
