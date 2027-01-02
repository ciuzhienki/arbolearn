"""Post hoc arithmetic checks without any recorded training data."""

import math
import unittest

import bounded
import crossover


class Check(unittest.TestCase):
    def test_interaction(self):
        self.assertEqual(crossover.contrasts([0, 3, 4, 10]), (3, 4, 6, 7, 3))

    def test_threshold_on_individual_labels(self):
        targets = (0.0, 1.0, 7 / 8)
        observed = crossover.scaled(0.5, targets, True)
        weights = [0.0, 0.0]
        for step in range(1, 33):
            updates = [[], []]
            for x, k in zip((-1, 0, 1), (0, 8, 7), strict=True):
                q = 0.5 + (weights[0] + weights[1] * x) / 4
                for i in range(8):
                    error = q - float(i < k)
                    slope = error / max(abs(error), 1.0)
                    updates[0].append(slope)
                    updates[1].append(slope * x)
            weights = [
                w - math.fsum(u) / 48 for w, u in zip(weights, updates, strict=True)
            ]
            if step in (4, 32):
                for w, v in zip(weights, observed[int(step == 32)], strict=True):
                    self.assertAlmostEqual(w, v, places=13)
        square = bounded.fit("Square", 0.5, targets, True)
        self.assertNotAlmostEqual(observed[-1][0], square[-1][0])


if __name__ == "__main__":
    unittest.main()
