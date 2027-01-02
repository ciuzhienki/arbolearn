"""Artificial packets, exact integer boundaries, and no research input stream."""

import os
import subprocess
import unittest
from fractions import Fraction as F

from catalog import CODES, COMPARISONS, DESIGNS, NAMES, PACKET, RECORD, ledger
from geometry import SETTINGS, TICKS, VARIANTS, D, Q, continuous, limits, truth
from oracle import assigned, boundaries, coefficients, oracle


def hand(block=0):
    points = (0, 1, D - 1, D // 2, D // 2 - 1, D // 8 - 1, D // 8, D // 4 + 3)
    cases = []
    for i in range(8):
        if block == 0:
            words = (points[i],) * 8
        else:
            words = tuple(points[(i + j) % 8] + D * (i + j) for j in range(8))
        cases.append(PACKET.pack(*words))
    return b"".join(cases)


class TestReference(unittest.TestCase):
    def test_all_ticks_and_signs(self):
        words = hand(0) + hand(1)
        cmd = [os.environ.get("OVERLAP_BIN", "./overlap"), "0", "2"]
        run = subprocess.run(cmd, input=words, capture_output=True, check=True)
        self.assertEqual(len(run.stderr.splitlines()), 1 + len(DESIGNS))
        self.assertEqual(len(run.stdout), 16 * len(VARIANTS) * RECORD.size)
        observed = iter(RECORD.iter_unpack(run.stdout))
        for i, packet in enumerate(PACKET.iter_unpack(words)):
            scene = SETTINGS[i % 8]
            for j, expected in enumerate(oracle(scene, packet)):
                values = next(observed)
                for name, y, t in zip(CODES, values, expected, strict=True):
                    self.assertEqual(y, t, (i, scene, j, name))
                self.assertEqual(
                    values[CODES.index("I.T")] > 0, values[CODES.index("I.U")] > 0
                )
                self.assertEqual(
                    values[CODES.index("I.T")] > 0, values[CODES.index("I.Row")] > 0
                )
                if not scene[2]:
                    self.assertEqual(values[-1] > 0, scene[0] > 0)

    def test_oriented_gate_and_center_grid(self):
        self.assertEqual(continuous(1, 2, False)[2:], (F(1, 32), F(1, 32)))
        table = truth(1, 2, True)
        self.assertEqual(F(table.ga - table.gb, D * 24 * Q), F(29, 1024))
        self.assertTrue(0 < abs(table.margin(1)) * 1024 < D * 24 * Q)
        bounds, packet = limits()
        self.assertEqual(bounds[1:], (F(13, 20), F(203, 40960)))
        self.assertEqual(packet, F(299397808067, 1099511627776))

    def test_residuals_and_centers(self):
        for tilt in (2, 3):
            a, b = boundaries(tilt, False), boundaries(-tilt, False)
            left, right = boundaries(tilt, True), boundaries(-tilt, True)
            for j in range(Q + 1):
                self.assertEqual(8 * (a[j] - b[j]), tilt * (left[j] - right[j]))
                self.assertEqual(right[j], D - left[Q - j])
            weights = coefficients("I", (7, 8, 909, Q - 3), tilt)
            for name in set(weights) - {"Zero", "Mid", "Forecast"}:
                self.assertEqual(sum(weights[name]), 0)

    def test_split_and_permutation(self):
        p = [32 + 3 * (2 * j + 1 - 8) for j in range(8)]
        self.assertEqual((sum(p[:5]), sum(p[:6])), (115, 156))
        self.assertEqual((128 - sum(p[:5]), sum(p[:6]) - 128), (13, 28))
        rows = [(1, 0, 0, 0), (13, 28, 0, 0), (0, 0, 3, 4), (0, 0, 2, 1)]
        self.assertEqual(assigned(rows), (F(1, 2), F(1, 2), F(-1, 2), F(-1, 2)))

    def test_budget(self):
        self.assertEqual(len(COMPARISONS), 160)
        self.assertEqual(tuple(ledger()), NAMES)
        self.assertEqual(ledger()["SG.All"]["assignment_products"], 24)
        self.assertEqual(ledger()["I.Pilot"]["terminal_calls"], 4)
        self.assertEqual(ledger()["Cheap"]["controller_steps"], 0)
        for tag, words in (
            ("I.T", 8),
            ("G.T", 5),
            ("SG.Mid", 5),
            ("Mirror.Residual", 4),
            ("Systematic.Direct", 2),
            ("Cheap", 0),
        ):
            self.assertEqual(ledger()[tag]["input_words_used"], words)
        self.assertEqual(4 * Q * Q, D)
        self.assertEqual(TICKS, 2**24)


if __name__ == "__main__":
    unittest.main()
