"""Check paired timing, independent seeds, and order without measured data."""

import itertools
import unittest
from collections import Counter

import review
from design import order
from evidence import upper


class Schedule(unittest.TestCase):
    def test_every_order_position_and_predecessor(self):
        labels = "75316024"
        rows = [order(labels, i) for i in range(8)]
        for column in zip(*rows, strict=True):
            self.assertEqual(set(column), set(labels))
        adjacent = Counter(pair for row in rows for pair in itertools.pairwise(row))
        self.assertEqual(adjacent, Counter(itertools.permutations(labels, 2)))

    def test_caps_proofs_and_clocks(self):
        truth = {0: 1, 1: -1}
        for arm in range(8):
            budget = 32 if arm < 4 else 64
            v = budget if arm % 2 == 0 else 15 * budget // 16
            stop = "B" if arm % 4 < 2 else "P"
            row = f"D {arm} {stop} {v} 23 70 1 90 95 99"
            self.assertEqual(review.readout(row, arm, truth, "9")[0], 1)
            for bad in (
                row.replace("95 99", "95 92"),
                row.replace(" 23 70", " 23 20"),
                row.replace(stop, "S"),
            ):
                with self.assertRaises(ValueError):
                    review.readout(bad, arm, truth, "9")
            solved = f"D {arm} S 5 5 35 0 90 95 99"
            self.assertEqual(review.readout(solved, arm, truth, "hex")[1]["solved"], 1)

    def test_panel_centering_and_lag_weights(self):
        self.assertAlmostEqual(review.variance([7, 8, 9], 0), 3)
        self.assertAlmostEqual(review.variance([7, 8, 9], 2), 2)
        self.assertEqual(review.clocks([[(1, 2)] * 32] * 2)["faster"], 0)
        parts = [[(x, 100) for x in (45, 48, 50, 57)] * 8, [(65, 100), (55, 100)] * 16]
        stats = review.clocks(parts)
        self.assertAlmostEqual(stats["ratio"], 0.55)
        self.assertEqual(stats["faster"], 1)
        self.assertEqual(review.clocks([parts[0], [(105, 100)] * 32])["faster"], 0)

    def test_severe_and_recovery_flags(self):
        changes = Counter()
        review.count_changes(changes, [-2, -2, 2, 0, 0, -1, 1, 0])
        review.count_changes(changes, [-1, 0, 1, 1, 1, -1, -1, 0])
        self.assertEqual((changes["bad_pools"], changes["good_pools"]), (1, 1))
        self.assertEqual((changes["win_to_loss"], changes["loss_to_win"]), (2, 1))
        for n, limit in ((5120, 213), (2048, 75)):
            self.assertLess(upper(limit, n, 0.05 / 18), 0.05)
            self.assertGreater(upper(limit + 1, n, 0.05 / 18), 0.05)

    def test_replay_keeps_evidence(self):
        first = b"D\t3\tP\t30\t31\t140\t6\t130\t145\t149\n"
        self.assertEqual(
            review.normalized(first), review.normalized(first.replace(b"145", b"146"))
        )
        self.assertNotEqual(
            review.normalized(first), review.normalized(first.replace(b"140", b"142"))
        )


if __name__ == "__main__":
    unittest.main()
