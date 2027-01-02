"""Verify interval endpoints and signed comparisons on artificial packets."""

import io
import os
import subprocess
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

from archive import timing
from blocks import Blocks, disagreement_upper, interval
from catalog import NAMES
from collect import collect
from geometry import COSTS, DEN, TICKS, truth
from summary import centers, geometry_table, slices
from test_overlap import hand


class TestBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words = hand(1) + hand(0)
        run = subprocess.run(
            [os.environ.get("OVERLAP_BIN", "./overlap"), "0", "2"],
            input=cls.words,
            capture_output=True,
            check=True,
        )
        cls.scores = run.stdout
        cls.blocks = Blocks().read(cls.words, io.BytesIO(cls.scores))

    def test_partitioned_collection(self):
        binary = Path(os.environ.get("OVERLAP_BIN", "./overlap"))
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            dest = Path(tmp) / "pieces"
            meta = collect(binary, self.words, 2, dest, 2)
            self.assertEqual(meta["blocks"], 2)
            self.assertEqual((dest / "scores.bin").read_bytes(), self.scores)
            with self.assertRaises(ValueError):
                timing([dest / "01.time", dest / "00.time"], 2)
            with self.assertRaises(ValueError):
                timing([dest / "00.time"], 2)
            with self.assertRaises(FileExistsError):
                collect(binary, self.words, 2, dest, 2)

    def test_require_all_decisions(self):
        for scores in (
            self.scores[:-1],
            self.scores + b"bad",
            bytes([1 ^ self.scores[0]]) + self.scores[1:],
        ):
            with self.assertRaises((ValueError, ArithmeticError)):
                Blocks().read(self.words, io.BytesIO(scores))

    def test_ranges(self):
        report = self.blocks.report("dev")
        self.assertEqual((len(report["passive"]), len(report["active"])), (12, 148))
        for grp in ("passive", "active"):
            for row in report[grp]:
                self.assertGreaterEqual(
                    row["weighted_upper"], row["weighted_disagreement"]
                )
                self.assertGreaterEqual(
                    row["weighted_disagreement"], abs(row["net_gain"])
                )
        main = self.blocks.report("main")
        self.assertEqual(len(main["candidate_pairs"]), 6)
        self.assertEqual(len(main["vs_direct"]), 40)
        for row in main["active"]:
            lo, hi = row["intervals"]["net"]
            self.assertLessEqual(lo, row["net_gain"])
            self.assertGreaterEqual(hi, row["net_gain"])
        data = slices(self.blocks)
        self.assertEqual(data["all"]["cells"], 480)
        self.assertEqual(data["all"]["methods"]["Cheap"]["avoidable"], 0)
        self.assertEqual(
            data["all"]["methods"]["Cheap"]["regret"],
            float(F(138437197763, 4123168604160)),
        )
        self.assertEqual(len(centers(self.blocks)), 16)
        self.assertEqual(sum(row["near_tie"] for row in geometry_table()), 2)
        self.assertEqual(sum(row["severe_boundary"] for row in geometry_table()), 4)

    def test_paired_direct_sum(self):
        x = NAMES.index("I.All")
        y = NAMES.index("I.T")
        record, blocks, _ = self.blocks.compare(x, y)
        gross = 0
        for b in (0, 1):
            raw = 0
            for row in self.blocks.rows:
                t = truth(*row.scene)
                for cost, bits in zip(COSTS, row.bits, strict=True):
                    left = (bits[x] >> b) & 1
                    right = (bits[y] >> b) & 1

                    def net(a, cost=cost, t=t):
                        return (
                            t.a - max(0, cost) * (DEN // 8)
                            if a
                            else t.b - max(0, -cost) * (DEN // 8)
                        )

                    raw += net(left) - net(right)
            self.assertEqual(raw, blocks[0][b])
            gross += raw
        self.assertEqual(record["net_gain"], gross / (2 * 480 * DEN))

    def test_tail_limits(self):
        bound = F(1, 4)
        n = 2048
        self.assertEqual(disagreement_upper(bound, bound, n), bound)
        self.assertEqual(disagreement_upper(F(0), F(0), n), 0)
        zero = disagreement_upper(F(), bound, n)
        # The exact zero-event tail at the returned endpoint is at most exp(-9).
        self.assertLess((1 - zero / bound) ** n, F(123410, 10**9))
        self.assertTrue(0 < zero < F(1, 200))
        a, b = interval([0] * 4096, 1, bound)
        self.assertEqual(-a, b)
        self.assertEqual(b, 154 * bound / (3 * 4095))

    def test_coarse_output_all_cost_boundaries(self):
        for c in COSTS:
            for direction in (-1, 0, 1):
                value = F(c, 8) + F(direction, 2**110)
                tick = -((-value * TICKS) // 1)
                self.assertEqual(tick > c * TICKS // 8, value > F(c, 8))


if __name__ == "__main__":
    unittest.main()
