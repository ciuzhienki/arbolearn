"""Small, archive-free controls for the separate prior breakdown."""
# usage: python3 -BS test_strong.py

import unittest
from collections import defaultdict

from cuts import Board, cuts, ranking
from strong import collect, ranks
from study import CASES, LIMITED, decode


class TestDirect(unittest.TestCase):
    def test_legal_edges_alone_determine_immediate_capture(self):
        edges = set(range(24))
        self.assertEqual(set(ranks(edges).values()), {0})
        for face in decode.boxes.FACES:
            remaining = edges.difference(face)
            self.assertEqual(set(ranks(remaining).values()), {0})
            for e in face:
                self.assertEqual(ranks(remaining | {e})[e], 1)

    def test_short_schedule_and_comparison_guard(self):
        b = Board(*decode.boxes._start(77))
        self.assertEqual(b.predict(32, 1, b.player), 4.0)
        self.assertEqual(b.predict(32, 4, b.player), 4.75)
        self.assertEqual(
            cuts(b, 32, 1), (5, {13, 10, 11, 20, 4, 14, 5, 22}, {11, 4, 20, 14}, 8)
        )
        self.assertEqual(
            cuts(b, 32, 4), (5, {13, 11, 14, 5, 2, 22, 20, 4}, {11, 14, 22, 4}, 8)
        )
        tied = {1: 0.0, 0: 0.0}
        self.assertEqual(ranking(tied, tied, [2], 1, (0, 1)), [1, 0])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            ranking(tied, {1: 0.0, 0: 1e-14}, [2], 1, (0, 1))

    def test_prior_beats_a_search_that_visited_an_optimum(self):
        labels = {0: 3, 1: 0}
        plays = {}
        for case in CASES:
            plays[*case, "Z"] = (0, 0, 1, 0, 0, 0, 0, 10)
            for method in ("M16", "T16", "W16", "M4", "W4", "T4", *LIMITED):
                plays[*case, method] = (1, 15, 12, 99, 3, 3, 8, 200)
        groups = defaultdict(list)
        collect(groups, "D", labels, plays, "T16")
        self.assertEqual(len(groups["D", 1, "all", "MC"]), 2)
        self.assertEqual(len(groups["D", 1, "all", "T16"]), 4)
        self.assertEqual(
            groups["D", 1, "v0_32", "M16"],
            [(3, 1, 0, 1, 1, 1, 0, 1, 0, 1, -3, 15, 12, 12, 99, 200)],
        )
        self.assertEqual(groups["D", 1, "v0_32", "Z"][0][-3], 0)
        self.assertEqual(len(groups["D", 1, "capture_tied", "M16"]), 4)
        plays[1, 1, 128, "Z"] = (1, 0, 1, 0, 0, 0, 0, 12)
        with self.assertRaisesRegex(ValueError, "prior changed"):
            collect(groups, "D", labels, plays, "T16")


if __name__ == "__main__":
    unittest.main()
