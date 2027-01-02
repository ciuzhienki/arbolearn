"""Small synthetic tests, independent of any registered outcomes."""

import unittest
from decimal import Decimal as D
from decimal import localcontext

import review_fitted as f


class Fitted(unittest.TestCase):
    def test_stops_and_terminal_rows(self):
        pay = f.rewards("throughput", [2] * 30)
        self.assertEqual(pay[:2], [(1, 26), (21, 46)])
        self.assertEqual(pay[4:6], [(-49, 26), (-29, 46)])
        first, last = f.prefixes([1, 3], [(1 << 30) - 1, 0, 1], pay)
        self.assertEqual(first[0], (1, 26, 1))
        self.assertEqual(last[0], (3, 53, 2))
        self.assertEqual(last[4], (3, -72, 0))
        self.assertEqual(f.rewards("recovery", [2] * 30)[0], (-36, 64))
        with self.assertRaises(ValueError):
            list(f.prefixes([1, 2], [0, 1 << 30], pay))

    def test_shared_action_blocks(self):
        # Project only the terminal stage. Earlier states tie at zero.
        z = [[D(i % 6 >= 4), *[D(0)] * 5] for i in range(30)]
        visible = [i // 6 % 3 for i in range(30)]
        with localcontext() as ctx:
            ctx.prec = 44
            self.assertEqual(f.fitted(z, visible, [(1, 0, 0)] * 30), bytes(30))
            for arm in range(3):
                rows = [(2, 200 * int(a == arm), 0) for a in visible]
                expected = bytes(arm if i % 6 >= 4 else 0 for i in range(30))
                self.assertEqual(f.fitted(z, visible, rows), expected)

    def test_budget_separates_means_from_tails(self):
        self.assertEqual(f.flags([0.0] * 224), (1, 0, 1))
        self.assertEqual(f.flags([-0.0005] * 224), (0, 0, 1))
        self.assertEqual(f.flags([-0.025] * 2 + [0.02] * 222), (1, 1, 1))
        self.assertEqual(f.flags([-0.025] * 3 + [0.02] * 221), (1, 1, 0))
        self.assertEqual(f.flags([-0.001] * 112 + [0.01] * 112), (0, 0, 1))


if __name__ == "__main__":
    unittest.main()
