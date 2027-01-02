"""Exercise the protected assignment and all three gates without archive data."""

import tempfile
import unittest
from pathlib import Path

import review


class Floor(unittest.TestCase):
    def test_tie_break(self):
        tied = [(0, 1, 2, 4)] * 8
        self.assertEqual(review.protect(tied), (2,) * 8)
        self.assertEqual(review.maximize(tied)[16][1], (0, 0, 0, 0, 4, 4, 4, 4))
        tied[0] = (0, 1, 2, 5)
        self.assertEqual(review.protect(tied), (4, 1, 1, 2, 2, 2, 2, 2))

    def test_rounding(self):
        self.assertEqual([review.quantize(x * 1e-9) for x in (-0.5, 0.5)], [-1, 1])

    def test_gates(self):
        self.assertEqual(review.interval([-0.2] * 32)[3], 1)
        self.assertLess(review.upper(367, 8192, review.ALPHA), 0.05)
        self.assertGreater(review.upper(368, 8192, review.ALPHA), 0.05)
        self.assertEqual(review.discordance([True], [True]), (0, 0, 1))
        self.assertEqual(review.discordance([False] * 6, [True] * 6), (0, 6, 1 / 64))

    def test_reference_is_the_anchor(self):
        def batch(regret):
            return ((regret,) * 8, (0,) * 8, (2,) * 8, 1)

        pools = [
            ("pilot", i, 1, {"floor": batch(1), "anchor": batch(0.5)})
            for i in range(32)
        ]
        _, _, changes, events = review.contrast(pools, "floor", "anchor")
        self.assertEqual(changes, [0.5] * 32)
        self.assertFalse(any(events))

    def test_missing_records(self):
        with (
            tempfile.TemporaryDirectory() as root,
            self.assertRaisesRegex(ValueError, "missing records"),
        ):
            review.analyze(Path(root) / "absent", [])


if __name__ == "__main__":
    unittest.main()
