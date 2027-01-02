"""Run offline without maps, archives, or a compiled worker."""

import unittest
from collections import defaultdict

from build import adapter
from capture import Trial, score
from metrics import choose, describe, difference, gate, intervals, multiplier, work
from replay import Map, flat


class DecisionTest(unittest.TestCase):
    def test_handles(self):
        src = adapter()
        self.assertIn("model.prediction((root, 0))", src)
        self.assertIn("&[(root as u32, seed)]", src)

    def test_world(self):
        game = Map(4, 7)
        self.assertEqual(game.q[10], [0, -2, -7, -3])
        self.assertEqual(game.row(10)[2], [6, 3, 1, 2])
        self.assertEqual(flat(game, 10, 11, 128, 8), (1, 8, 32, 7, [4] * 4))
        self.assertEqual(flat(game, 10, 11, 32, 4), (0, 4, 0, 4.5, [2] * 4))
        station = Map(32, 7)
        self.assertEqual(station.q[10][2], 25)
        self.assertEqual(flat(station, 10, 11, 128, 4), (9, 4, 0, 5, [1] * 32))
        short = flat(station, 10, 11, 32, 8)
        self.assertEqual((short[0], sum(short[4]), short[2]), (2, 4, 0))

    def test_coverage(self):
        r = score([9, 6, 3, 1], 32, (2, 3, 1, 2, [0, 11, 21, 0]))
        self.assertEqual(r.missed, 3)
        self.assertEqual(describe([r], 4)[10:13], (0.5, 0, 3))
        self.assertEqual(describe([r], 4)[13], 3)
        self.assertEqual(work([r], "K1", 4, 32), (32, 31, 1, 33, 0, 33, 0, 3, 3))
        self.assertEqual(work([r], "F4", 4, 32)[:7], (32, 31, 1, 0, 8, 8, 24))
        with self.assertRaises(AssertionError):
            score([9, 6], 32, (1, 2, 1, 2, [32, 0]))

    def test_zero_opportunity_and_threshold(self):
        tied = score([2, 2], 32, (1, 2, 0, 1, [1, 31]))
        self.assertEqual(describe([tied], 2)[5:9], ("NA", 1, 0, 0))
        self.assertEqual(difference(tied, tied), (0, 0))
        loss = tied._replace(chosen=0, span=8)
        best = tied._replace(span=8)
        self.assertEqual(difference(loss, best), (-2, 1))
        self.assertEqual(difference(best, loss), (2, -1))

    def test_gate(self):
        self.assertAlmostEqual(multiplier(), 3.23270111986)
        x = intervals([0] * 32 * 24 + [1] * 32 * 24, 1.0)
        self.assertEqual(x[3:], (0, 1))
        self.assertAlmostEqual(x[2] - x[0], 0.5 / (47**0.5))
        good = (0.125, 0.1, 0.15, 0.02, 0.23)
        safe = (0, 0, 0.01)
        self.assertEqual(gate("K", good, (0.0, 0.0, 0.0), True), (0, 0, 0))
        self.assertEqual(gate("K", good, safe, True), (1, 1, 1))
        self.assertEqual(gate("W", good, safe, True), (1, 1, 0))
        self.assertEqual(gate("K", good, (0, 0, 0.01001), True), (0, 0, 0))
        self.assertEqual(gate("F", (0, -0.125, 0, -0.125, 0), safe, True), (1, 0, 1))
        self.assertEqual(gate("K", (*good[:3], 0, 1), safe, True), (1, 0, 1))

    def test_selection(self):
        row = Trial(0, 1, 2, 2, 0, 1, 0, 1, 0)
        cells = defaultdict(lambda: [row])
        cells[32, 32, "T4"] = [row._replace(chosen=2)]
        cells[32, 32, "M16"] = [row._replace(chosen=2)]
        cells[4, 32, "M16"] = [row._replace(chosen=2)]
        chosen, _ = choose(cells)
        self.assertEqual(chosen[32, 32, "C"], "T4")
        self.assertEqual(chosen[4, 32, "C"], "T16")
        self.assertEqual(chosen[32, 128, "C"], "T16")


if __name__ == "__main__":
    unittest.main()
