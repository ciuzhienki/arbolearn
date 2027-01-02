"""Check the root choices and bias cancellation without a build or measurements."""

import math
import unittest

import run


def scales(parent, children):
    count = len(children)
    mean = sum(children) / count
    return [
        math.sqrt(sum((x - parent) ** 2 for x in children) / (2 * count)),
        math.sqrt(sum(max(0, x - parent) ** 2 for x in children) / count),
        math.sqrt(sum((x - mean) ** 2 for x in children) / (count - 1)),
    ]


def choices(parent, children):
    # One visit per child. The second action has twice the weight of the first.
    result = []
    for s in scales(parent, children):
        values = [x / max(s, 1e-8) for x in children]
        values[1] += math.log(2)
        result.append(values.index(max(values)))
    return result


class TestDispersion(unittest.TestCase):
    def test_unseen_payoffs(self):
        children = [0.5, 0.375, -1, -1]
        actions = choices(0.5, children)
        self.assertEqual(actions, [1, 0, 1])
        for labels, loss in [(children, 0.125), ([0.375, 0.5, -1, -1], -0.125)]:
            self.assertEqual(labels[actions[1]] - labels[actions[0]], loss)

    def test_shared_offset(self):
        for parent, shift, expected in [
            (0.5, 0, [0, 0, 0]),
            (0.875, 0, [1, 0, 0]),
            (0.5, 0.375, [1, 1, 0]),
        ]:
            x = [0.5 + shift, 0.375 + shift]
            self.assertEqual(choices(parent, x), expected)
            self.assertAlmostEqual(scales(parent, x)[2] ** 2, 1 / 128)

    def test_delivery_reference(self):
        units = run.delivery()
        self.assertEqual(len(units), 48)
        for p, v, expected in [(0, 1, (681, 44)), (1, 0, (131, 724))]:
            z, a = 0, 0
            for unit in units.values():
                labels, direct, look = run.route(unit.seed, p, v)
                z += max(labels) - labels[direct]
                a += max(labels) - labels[look]
            self.assertEqual((z, a), expected)


if __name__ == "__main__":
    unittest.main()
