"""First appearance, support and both native readouts on synthetic menus."""

import unittest
from fractions import Fraction as F
from itertools import combinations, permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from cuts.test_cuts import packets
from exact import support
from native import build, compare
from order import sequence


def generated():
    for prior, lo, hi, m, q, rows in packets():
        yield prior, lo, hi, rows, dict(enumerate(zip(m, q, strict=True)))


class DiscoveryTests(unittest.TestCase):
    def test_average_all_first_orders(self):
        p = [1, 3, 6, 8]
        m = [2, 2, 3, 5]
        q = [F(-1, 2), 1, 0, -1]
        for k in range(2, 6):
            total = payoff = 0
            for d in range(1, len(p) + 1):
                for labels in combinations(range(len(p)), d):
                    x = z = 0
                    paid = {i: (m[i], q[i]) for i in labels}
                    for order in permutations(labels):
                        y, prob = sequence(p, 2, 5, k, order, paid, rational=True)
                        self.assertGreater(prob, 0)
                        self.assertLessEqual(min(q[i] for i in labels), y)
                        self.assertLessEqual(y, max(q[i] for i in labels))
                        x += y * prob
                        z += prob
                    target = support.condition(p, 2, 5, k, {i: m[i] for i in labels})
                    self.assertEqual(x / z, sum(q[i] * target[i] for i in labels))
                    total += z
                    payoff += x
            self.assertEqual(total, 1)
            self.assertEqual(payoff, F(-35, 66))

    def test_rust_readout(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            build(exe)
            n, worst = compare(exe, generated())
        self.assertEqual(n, 138)
        self.assertLess(max(worst.values()), 2e-13)

    def test_reject_invalid_orders(self):
        for row in ([], [0, 0], [-1], [1]):
            with self.assertRaises(ValueError):
                sequence([1], 1, 2, 4, row, {0: (2, 0)})


if __name__ == "__main__":
    unittest.main()
