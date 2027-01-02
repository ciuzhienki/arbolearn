"""Synthetic gradient checks. No training, records, or third-party modules."""

import unittest
from fractions import Fraction as F
from itertools import permutations

from contraction import contract, costs, f32, witness


def clip(error):
    return min(1, max(-1, error))


def huber(error):
    return error**2 / 2 if abs(error) <= 1 else abs(error) - F(1, 2)


class Accumulation(unittest.TestCase):
    def test_independent_differences_with_weights_actions_and_masks(self):
        # Two states, shuffled. Only one state has two active units.
        inputs = ((1, 0), (F(1, 2), 1)) * 2
        masks = ((2, 0), (0, 2), (0, 2), (2, 2))
        columns = ((1, -2), (-1, 1))
        actions = (0, 0, 1, 1)
        measures = (1, 3, 4, 2)
        errors = (F(1, 3), -2, F(2, 5), F(1, 6))
        matrix = [[1, -1], [1, 2]]

        def score(i):
            x = inputs[i]
            pre = [
                F(1, 4) + x[0] * matrix[0][j] + x[1] * matrix[1][j] for j in range(2)
            ]
            col = columns[actions[i]]
            return sum(max(0, pre[j]) * masks[i][j] * col[j] for j in range(2))

        fixed = [score(i) - errors[i] for i in range(4)]

        def loss():
            e = [score(i) - fixed[i] for i in range(4)]
            own = sum(measures[i] * huber(e[i]) for i in range(4))
            paired = sum((e[i] - e[i + 2]) ** 2 for i in range(2)) / 2
            return (own + paired) / sum(measures)

        # Exact central differences in one quadratic region.
        expected = [[0, 0], [0, 0]]
        step = F(1, 128)
        for i in range(2):
            for j in range(2):
                matrix[i][j] += step
                plus = loss()
                matrix[i][j] -= 2 * step
                minus = loss()
                matrix[i][j] += step
                expected[i][j] = (plus - minus) / (2 * step)

        adjoints = []
        for i, error in enumerate(errors):
            slope = measures[i] * clip(error) + error - errors[i ^ 2]
            slope /= sum(measures)
            gate = (1, i % 2)
            col = columns[actions[i]]
            adjoints.append(
                tuple(slope * gate[j] * masks[i][j] * col[j] for j in range(2))
            )
        for order in permutations(range(4)):
            x = [inputs[i] for i in order]
            g = [adjoints[i] for i in order]
            for mode in (False, True):
                actual = contract(x, g, grouped=mode)
                self.assertEqual(actual, tuple(map(tuple, expected)))

    def test_early_merges_fail(self):
        # Opposite residuals and opposite action columns reinforce one another.
        a, b = F(1, 2), F(-1, 2)
        self.assertEqual(a + b, 0)
        self.assertEqual(a * 1 + b * -1, 1)
        self.assertEqual((clip(0) + 3 * clip(4)) / 4, 0.75)
        self.assertEqual(clip((0 + 3 * 4) / 4), 1)

    def test_batch_centering_keeps_multiplicity(self):
        # Differentiate the first centered output with respect to a scalar weight.
        x = ((1,), (1,), (4,))
        adjoints = ((F(2, 3),), (F(-1, 3),), (F(-1, 3),))
        self.assertEqual(contract(x, adjoints, grouped=True), ((-1,),))
        self.assertEqual(1 - F(1 + 4, 2), F(-3, 2))

    def test_reassociation_reverses_strict_decisions(self):
        rows, left = witness(False)
        grouped, right = witness(True)
        self.assertEqual(rows[1:], (-(2**-26),) + (0.25,) * 4)
        self.assertEqual(rows[1:], grouped[1:])
        self.assertEqual((rows[0], grouped[0]), (-(2**-25), 2**-25))
        for (a, b), (c, d) in zip(left, right, strict=True):
            self.assertGreater(a - b, 1e-5)
            self.assertGreater(d - c, 1e-5)

    def test_no_initial_tie_is_needed(self):
        # Move the second action and both its labels by a representable offset.
        for k in (-4, -3, -2, -1, 1, 2, 3, 4):
            offset = k * 2**-21
            self.assertEqual(f32(4 + offset) - 4, offset)
            _, left = witness(False, offset)
            _, right = witness(True, offset)
            for (a, b), (c, d) in zip(left, right, strict=True):
                self.assertGreater(a - b, 1e-5)
                self.assertGreater(d - c, 1e-5)

    def test_one_hot_keeps_the_scalar_reduction(self):
        x = ((1, 0), (0, 1)) * 3
        g = ((1,), (1,), (2**-25,), (-(2**-25),), (-1,), (-1,))
        self.assertEqual(
            contract(x, g, grouped=False, cast=f32),
            contract(x, g, grouped=True, cast=f32),
        )

    def test_no_repetition_offers_no_product_saving(self):
        before, after, adds, _ = costs(31, 31, 9, 2)
        self.assertEqual((before, adds), (after, 0))
        self.assertEqual(costs(148, 37, 48, 4), (1184148, 507492, 14097, 18796))


if __name__ == "__main__":
    unittest.main()
