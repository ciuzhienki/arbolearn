"""Small synthetic panels. No experimental inputs or records are read."""

import unittest

from screen import build, candidates, excluded, score, tasks


def table():
    # The first action has two equally likely continuations, paying 0 and 1. The other is worth 5/8.
    rows = (
        tasks.Node((), (1, 1), (0,), ((1, 0), (2, 0))),
        tasks.Node((), (1, 1), (0,), ((3, 0), (3, 512))),
        tasks.Node((), (1, 1), (320,), ((3, 320), (3, 320))),
        tasks.Node((), (1, 1), (0,), ((3, 0), (3, 0))),
    )
    return tasks.Table(rows, True, 0)


class Screen(unittest.TestCase):
    def test_synthetic(self):
        root = build(table(), 0, 6)
        self.assertEqual(tuple(e.child.credits for e in root.edges), (3, 3))
        self.assertEqual(candidates(table(), 0, 6), ((1,), (0, 1)))
        with self.assertRaises(ValueError):
            build(table(), 0, 1)

    def test_distinct_addresses(self):
        # The two child roots occupy slots 1 and 5. Their midpoint offsets straddle 1/2.
        root = build(table(), 1, 8)
        counts = [
            tuple(child.child.credits for child in edge.child.edges)
            for edge in root.edges
        ]
        self.assertEqual(counts, [(2, 1), (1, 2)])

    def test_ties_and_direction(self):
        row = score((0, 26, 52), 2, (0, 1), (0, 1))
        self.assertEqual((row["original_low"], row["original_high"]), (26, 52))
        self.assertEqual((row["severe"], row["wins"]), (1, 0))
        self.assertEqual(row["floor"], 26)
        reverse = score((0, 26, 52), 0, (1,), (1, 2))
        self.assertEqual((reverse["severe"], reverse["wins"]), (0, 1))
        self.assertEqual(reverse["floor"], 0)

    def test_margin(self):
        self.assertTrue(excluded({"flat": 3966, "floor": 2000, "n": 768}))
        self.assertFalse(excluded({"flat": 3966, "floor": 1999, "n": 768}))
        self.assertFalse(excluded({"flat": 64, "floor": 0, "n": 25}))


if __name__ == "__main__":
    unittest.main()
