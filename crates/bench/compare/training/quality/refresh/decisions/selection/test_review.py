"""Check action order, empirical targets, checkpoint ties, and averaging."""

import unittest

from review import align, legal_values, oracle
from validation import compare, labels, select


class Selection(unittest.TestCase):
    def test_columns_are_in_legal_order(self):
        order = [[2, 0, 1], [], [0], [1, 0]]
        flat = [3, 1, 2, -1, 7, 6]
        rows = legal_values(flat, order)
        self.assertEqual(rows, ((3, 1, 2), (-1,), (7, 6)))
        self.assertEqual(rows, align([[1, 2, 3], [], [-1], [6, 7]], order))
        for bad in (flat[1:], flat + [4], [float("nan")] * 6, [0.1] * 6):
            with self.assertRaises(ValueError):
                legal_values(bad, order)

    def test_latest_ties_and_averaged_scores(self):
        truth = ((2.0, 0.0), (3.0,))
        q1 = ((2.0, 1.0), (4.0,))
        a, b = compare(1, 0.0, q1, truth), compare(2, 0.0, q1, truth)
        readers = select([a, b], truth)
        for key in ("final", "training", "validation", "regret", "agreement"):
            self.assertIs(readers[key], b)
        c = compare(3, 2.0, ((0.0, 2.0), (2.0,)), truth)
        result = select([a, c], truth)
        self.assertEqual(result["average"].q, ((1.0, 1.5), (3.0,)))
        self.assertIs(result["regret"], a)
        self.assertIs(result["final"], c)
        self.assertGreater(result["average"].regret, 0)
        for points in ([], [c._replace(late=-1.0)], [result["average"]]):
            with self.assertRaises(ValueError):
                select(points, truth)

    def test_deterministic_validation_recovers_the_model(self):
        fitted = labels("cliff", 15)
        self.assertEqual(fitted, labels("cliff", 31))
        for row, target in zip(fitted, oracle("cliff")[2], strict=True):
            for value, expected in zip(row, target, strict=True):
                self.assertAlmostEqual(value, expected, places=10)
        for task in ("lake", "inventory"):
            self.assertEqual(labels(task, 15), labels(task, 15))
            self.assertNotEqual(labels(task, 15), labels(task, 31))


if __name__ == "__main__":
    unittest.main()
