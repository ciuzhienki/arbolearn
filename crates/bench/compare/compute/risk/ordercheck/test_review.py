"""Check the tie, pricing, and accounting controls without archived observations."""

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from review import Score, build, compare, coverage, paired, panels


class Tests(unittest.TestCase):
    def test_planner(self):
        with TemporaryDirectory() as tmp:
            exe = build(Path(tmp), tests=True)
            subprocess.run(
                [exe, "--test-threads=1", "model::replay::tests"], check=True
            )

    def test_digest_before_replay(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "blind1.txt.xz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "wait archive"):
                next(panels(None, Path(tmp)))

    def test_block_pairing(self):
        self.assertEqual(paired([1, 2, 3, 4, 5] * 2, 5), (3, 3, 3))
        baseline = Score("0", 0, -14.0, 1.0, 0.0)
        wait = Score("2", 1, -64.0, 0.0, 0.0)
        scores = {(0, "B", "Original"): baseline, (0, "B", "Exact"): wait}
        values = compare([(4, scores, {})] * 2, 0, 1, "Exact", "B", "B")
        self.assertEqual(values[:6], [2, 2, 2, 0, 2, 0])
        self.assertEqual(values[8:13], [-50, -50, -50, -1, 0])

    def test_coverage_and_price_interactions(self):
        costs = {
            "Both": 5,
            "Anchor": 10,
            "LateCheck": 9,
            "LateMenu": 12,
            "FlatCheck": 5,
            "FlatMenu": 7,
            "MaskCheck": 6,
            "MaskMenu": 5,
        }
        scores = {
            (2, name, "Original"): Score(str(cost), 0, -cost, 0, 0)
            for name, cost in costs.items()
        }
        group = [(4, scores, {2: (6, 2, 1)})] * 2
        totals = coverage(group, 2, 1)
        self.assertEqual(totals[:11], [2, 12, 2, 4, 2, 2, 2, 2, 2, 2, 0])
        self.assertEqual(totals[11:], [2] * 3 + [4] * 3 + [-1] * 3)
        with self.assertRaisesRegex(ValueError, "outside checks"):
            coverage([(4, scores, {2: (0, 0, 0)})] * 2, 2, 1)


if __name__ == "__main__":
    unittest.main()
