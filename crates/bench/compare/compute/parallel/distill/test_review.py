# usage: python3 -BS test_review.py
"""Small offline tests for the exact teacher, interval families, and stopping rules."""

import math
import unittest

import proof
import report


class TestDistill(unittest.TestCase):
    def test_load(self):
        p = proof.Course("load", 7, 0, False)
        p.items = [(1, 1)] * 6 + [(2, 3), (2, 9)]
        self.assertEqual(p.scores(6, 2, True), {0: 36, 1: 12})
        self.assertEqual(p.options(7, 0), {0: (0, 0)})
        with self.assertRaises(ValueError):
            p.replay("dp", [0, 0], None)

    def test_storage(self):
        p = proof.Course("storage", 17, 0, False)
        p.items = [(0, 4)] * 7 + [(0, 9)]
        self.assertEqual(p.scores(6, 0, True), {0: 0, 1: 11})
        self.assertEqual(p.options(7, 0), {0: (0, 0), 1: (1, -36)})
        self.assertNotIn(1, p.options(7, 3))
        self.assertEqual(p.scores(7, 3, True), {0: 0, 2: 27})
        self.assertEqual(len(p.inputs(7, 2)), 10)

    def test_legal_projection(self):
        p = proof.Course("load", 5, 2, True)
        p.items = [(5, 10)] * 8
        w = [0.0] * (19 * 16 + 34)
        w[-1] = 1.0
        self.assertEqual(p.replay("F0", [3**7, 40], w)[3], 7)
        with self.assertRaises(ValueError):
            p.replay("F0", [3**7 + 1, 40], w)

    def test_thresholds(self):
        x = [[0] * 64 for _ in range(16)]
        y = [r[:] for r in x]
        x[0][0] = -report.SEVERE
        pair = report.paired(x, y)
        self.assertEqual(pair[5:8], (1, 1, 1))
        self.assertAlmostEqual(pair[-2], pair[-1] / 52)
        self.assertEqual(report.recover(99, 3, 5), 50)
        self.assertEqual(report.recover(99, 3, 3), "none")
        with self.assertRaises(ValueError):
            report.paired(x[:8], y[:8])

    def test_coverage(self):
        def integral(theta):
            v = theta
            for n in range(2, 15, 2):
                v = (math.sin(theta) * math.cos(theta) ** (n - 1) + (n - 1) * v) / n
            return v

        for critical, n in ((report.T15, 4), (3.71289610166862, 24)):
            covered = integral(math.atan(critical / math.sqrt(15))) / integral(
                math.pi / 2
            )
            self.assertAlmostEqual(covered, 1 - 0.05 / n)


if __name__ == "__main__":
    unittest.main()
