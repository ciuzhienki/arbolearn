"""Verify the observed evidence, disabled control, and paired tail metrics."""

import unittest

from review import Crossings, Decision, base, choose, trial

MENU = (0, "-" * 37)
SCORES = ["-64", "0", "0"] * 2


def rows(exits, hits, *, n=43, moved=None):
    yield [
        "escape",
        "guard",
        "0",
        "96",
        *(["0"] * 36),
        str(n),
        "0" * 36 + exits,
        "0" * 36 + hits,
        "2" * 37,
        *SCORES,
    ]
    if moved is not None:
        yield ["escape", "move", "2" * 36 + moved, *SCORES]


class EscapeTests(unittest.TestCase):
    def test_no_unique_exit_or_original_leaves(self):
        self.assertEqual(choose("2", 3, 0), "2")
        self.assertEqual(choose("2", 3, 3), "2")
        self.assertEqual(choose("2", 12, 4), "2")
        self.assertEqual(choose("4", 1, 0), "4")
        self.assertEqual(choose("2", 9, 1), "3")

    def test_change_has_identical_cost(self):
        pilot = [0] * 36 + [4]
        pair = rows("b", "7", moved="3")
        left, right = trial(pair, MENU, 0.99, 0, 96, 18, pilot, False)
        self.assertEqual((left.commands[-1], right.commands[-1]), ("3", "2"))
        self.assertEqual((left.probes, right.probes), (43, 43))
        with self.assertRaisesRegex(ValueError, "substitution"):
            trial(rows("b", "7", moved="0"), MENU, 0.99, 0, 96, 18, pilot, False)

    def test_whole_never_supplies_probe_evidence(self):
        pair = rows("0", "0", n=0)
        a, b = trial(pair, MENU, 1.0, 0, 96, 0, [0] * 37, False)
        self.assertEqual(a, b)
        with self.assertRaisesRegex(ValueError, "Whole"):
            trial(rows("1", "0", n=0), MENU, 1.0, 0, 96, 0, [0] * 37, False)

    def test_positive_minimum_and_strict_threshold(self):
        left = Decision("3" * 37, 43, (-10.0, 0.0, 0.0, -1000.0, 0.0, 1.0), 1)
        right = Decision("2" * 37, 43, (-11.0, 0.0, 0.0, -1001.0, 0.0, 1.0), 1)
        stats = Crossings()
        n = base.TRIALS
        for h in (1200, 1201):
            totals = [[*(v * n for v in r.scores), 43 * n, 0, 0] for r in (left, right)]
            stats.add(h, *totals, [left] * n, [right] * n)
        self.assertEqual(stats.worst, [-10, -11, 1, -1000, -1001, 1])
        self.assertEqual((stats.recovered, stats.introduced), (2 * n, 0))
        self.assertEqual(len(stats.clusters[1]), 2 * n)
        self.assertEqual(stats.summary()[0], 2)


if __name__ == "__main__":
    unittest.main()
