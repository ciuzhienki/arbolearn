"""Independent labeled enumeration for four particles."""

import unittest
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import accumulate, product
from math import prod

from parent_law import plan, select
from particle_screen import coefficients, payouts


def discrete(indices, weights, m, stratified):
    """All rational CDF changes lie on this integer offset grid."""
    cdf = tuple(accumulate(weights[i] for i in indices))
    denominator = cdf[-1]
    samples = []
    for offset in range(denominator):
        sample = tuple(
            indices[bisect_right(cdf, (j * denominator + offset) // m)]
            for j in range(m)
        )
        samples.append(sample)
    if not stratified:
        return Counter(samples)
    marginals = [Counter(slot) for slot in zip(*samples, strict=True)]
    return {
        tuple(i for i, _ in row): prod(count for _, count in row)
        for row in product(*(c.items() for c in marginals))
    }


def labeled(states, stratified):
    weights = [(56, 28, 1)[s] for s in states]
    laws = [
        discrete((0, 1), weights, 1, stratified),
        discrete((2, 3), weights, 1, stratified),
        discrete((0, 1, 2, 3), weights, 2, stratified),
    ]
    denominator = prod(sum(law.values()) for law in laws)
    children = defaultdict(int)
    retained = 0
    means = [0] * 4
    for (a, x), (b, y), (both, z) in product(*(law.items() for law in laws)):
        labels = a + b + both
        p = Q(x * y * z, denominator)
        retained += len(set(labels)) * p
        slots = [states[i] for i in labels]
        children[tuple(slots.count(s) for s in range(3))] += p
        for i in labels:
            means[i] += p
    return children, retained, means


class ParentTests(unittest.TestCase):
    def test_labeled_slots_and_corrected_mass(self):
        for warned, method in product(range(3), ("Guard", "Strat")):
            labels = (0, 0) + (1,) * (2 - warned) + (2,) * warned
            expected, kept, means = labeled(labels, method == "Strat")
            selected = plan(2, warned, method)
            self.assertEqual(selected.children, expected)
            self.assertEqual(selected.retained, kept)
            for i, state in enumerate(labels):
                self.assertEqual(
                    selected.mass[state] * means[i], Q((56, 14, 2)[state], 128)
                )

    def test_split_payout_coins_and_ties(self):
        for counts in ((2, 1, 1), (1, 0, 3), (4, 0, 0)):
            a, b, w = counts
            # A fair coin per safe slot and two bits per alarm slot.
            factors = (Q(1, 2), Q(3, 4), Q(1, 4))
            result = payouts(counts, factors, Q(1, 4))
            chosen = unseen = squared_error = 0
            for draws in product(range(4), repeat=4):
                safe = sum(1 if d < 2 else -1 for d in draws[:a]) * Q(1, 8)
                losses = draws[a + b :].count(0)
                risky = Q(3 * b + w - 16 * losses, 4)
                chosen += risky > safe
                unseen += risky > safe and not losses
                squared_error += (risky - Q(1, 2)) ** 2
            self.assertEqual(result["choose_b"], Q(chosen, 256))
            self.assertEqual(result["unseen_severe"], Q(unseen, 256 * 32))
            self.assertEqual(result["mse_b"], squared_error / 256)

    def test_support(self):
        with self.assertRaisesRegex(ValueError, "support"):
            select([], [], [], False)
        with self.assertRaisesRegex(ValueError, "support"):
            select([0, 1], [1, 0], [(2, (0, 1))], False)
        with self.assertRaisesRegex(ValueError, "empty pool"):
            select([0], [1], [(1, (1,))], True)
        with self.assertRaisesRegex(ValueError, "unsupported label"):
            select([0, 1], [1, 1], [(2, (0,))], False)

    def test_trigger_and_offsets(self):
        self.assertEqual(plan(2, 0, "Trigger").offsets, 0)
        self.assertEqual(plan(2, 2, "Trigger"), plan(2, 2, "Guard"))
        for w in range(3):
            self.assertEqual(plan(2, w, "Strat").offsets, 4)
            self.assertEqual(plan(2, w, "Guard").offsets, 3)
            self.assertEqual(plan(2, w, "Route").offsets, 3 + int(w == 1))
            self.assertTrue(all(k[2] > 0 for k in plan(2, 1, "Route").children))

    def test_readouts(self):
        mass = (Q(7, 16), Q(1, 16), Q(1, 32))
        counts = (2, 1, 1)
        self.assertEqual(
            coefficients("Guard", mass, counts), (Q(1, 2), Q(1, 2), Q(1, 4))
        )
        self.assertEqual(
            coefficients("Ratio", mass, counts), (Q(1, 2), Q(2, 3), Q(1, 3))
        )
        self.assertEqual(coefficients("Raw", mass, counts), (Q(1, 2),) * 3)


if __name__ == "__main__":
    unittest.main()
