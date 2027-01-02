"""Exact boundary cases for the suffix and stopping contracts."""

import math
import unittest

from runs import jobs
from summary import rank, report


def winner(costs):
    return costs.index(min(costs))


class Contract(unittest.TestCase):
    def test_new_draw_cannot_inherit_old_suffix(self):
        # Prefix costs one and zero. Each suffix pays twice its own bit.
        plain = [winner([1 + 2 * a, 2 * b]) for a in (0, 1) for b in (0, 1)]
        reused = [winner([1 + 2 * a, 2 * a]) for a in (0, 1) for _ in (0, 1)]
        self.assertEqual(plain.count(0), 1)
        self.assertNotIn(0, reused)

    def test_order_and_distribution_belong_to_model(self):
        # A fair bit with opposite chance order preserves each law.
        self.assertEqual(
            sorted(2 * z for z in (0, 1)), sorted(2 * (1 - z) for z in (0, 1))
        )
        z = 0
        self.assertNotEqual(
            winner([1 + 2 * z, 2 * (1 - z)]), winner([1 + 2 * z, 2 * z])
        )

        # The same ticket gives an ordinary increment at one rate and a spike at the other.
        def demand(rate):
            return 16 if 510 >= 512 - rate else 1

        self.assertNotEqual(winner([2, demand(1)]), winner([2, demand(4)]))

    def test_hidden_history_and_discount(self):
        # Equal charge and output can conceal different remaining warranty charges.
        start = [1, 0]
        private = [0, 3]
        full = [x + y for x, y in zip(start, private, strict=True)]
        self.assertNotEqual(winner(start), winner(full))
        prefix = [0, 1]
        full = [x + 2 * d for x, d in zip(prefix, [1, 0], strict=True)]
        self.assertNotEqual(winner(prefix), winner(full))

    def test_common_shift_changes_tail(self):
        prefix = [[0, 2], [1, 0]]
        complete = [[a + 10, b] for a, b in prefix]
        for scenarios in (prefix, complete):
            self.assertEqual(winner(list(map(sum, scenarios))), 1)
        self.assertNotEqual(
            winner(list(map(max, prefix))), winner(list(map(max, complete)))
        )

    def test_symmetric_order_statistics(self):
        n = 128
        k = rank(n)
        tail = sum(math.comb(n, i) for i in range(k))
        self.assertLessEqual(640 * tail, 1 << n)
        self.assertGreater(640 * (tail + math.comb(n, k)), 1 << n)
        self.assertEqual(report(list(range(n))), (k - 1, n - k))
        self.assertEqual(report([3] * n), (3, 3))

    def test_paired_inputs_and_offline_order(self):
        roots = set()
        cold = False
        for label, cmd, _ in jobs("development", bytes(16)):
            if label[0] == "query":
                self.assertFalse(cold)
                roots.add((cmd[1:5], cmd[8], cmd[9], cmd[-8:]))
            if label[0] == "cold":
                cold = True
        self.assertTrue(cold)
        self.assertEqual(len(roots), 16)


if __name__ == "__main__":
    unittest.main()
