"""Small exact comparisons. No simulation, external data, or length limit."""

import unittest
from fractions import Fraction as F
from itertools import combinations, product

from skeletons import append, condition, generate, raw


class EndpointTests(unittest.TestCase):
    def test_unbounded_lists(self):
        top = 2**64 - 1
        menus = [
            ((7,), 1, 7, (4,)),
            ((1, 2, 4), 2, 7, (7, 4, 2)),
            ((top - 4, 4), 1, top, (top - 1, top)),
            ((1, top - 1), top - 2, top, (top - 2, top - 1)),
        ]
        menus.extend(((3, 1), 1, 3, m) for m in product(range(1, 4), repeat=2))
        for p, low, high, m in menus:
            with self.subTest(prior=p, low=low, high=high, multipliers=m):
                self.check_menu(p, low, high, m)

    def check_menu(self, p, low, high, m):
        joint = raw(p, low, high, m)
        masses = {s: sum(row) for s, row in joint.items()}
        paths = list(generate(p, low, high))
        self.assertEqual(len(paths), len(masses))
        self.assertEqual(dict(paths), masses)
        self.assertEqual(sum(masses.values()), 1)
        self.assertEqual(len(joint), {1: 2, 2: 18, 3: 270}[len(p)])
        for word, mass in paths:
            probability, winners = condition(p, low, high, m, word)
            self.assertEqual(probability, mass)
            self.assertEqual(sum(winners), 1)
            self.assertEqual(tuple(x * mass for x in winners), joint[word])

        weights = [a * b for a, b in zip(p, m, strict=True)]
        for i, w in enumerate(weights):
            self.assertEqual(sum(row[i] for row in joint.values()), F(w, sum(weights)))
        for size in range(len(p) + 1):
            for group in combinations(range(len(p)), size):
                inside = sum(p[i] for i in group)
                stop = (sum(p) - inside) * low
                avoid = sum(x for s, x in paths if set(s).isdisjoint(group))
                self.assertEqual(avoid, F(stop, stop + inside * high))

    def test_two_lists_with_shared_scores(self):
        p, m = (1, 2), (3, 1)
        rows = []
        for word, mass in generate(p, 1, 4):
            _, wins = condition(p, 1, 4, m, word)
            rows.append((set(word), mass, wins))
        pair = [F(0)] * 4
        paid = [F(0)] * 2
        for (s, a, u), (t, b, v) in product(rows, repeat=2):
            for i in s | t:
                paid[i] += a * b
            for i, j in product(range(2), repeat=2):
                pair[2 * i + j] += a * b * u[i] * v[j]
        self.assertEqual(pair, [F(x, 25) for x in (9, 6, 6, 4)])
        self.assertEqual(paid, [1 - F(2, 6) ** 2, 1 - F(1, 9) ** 2])

    def test_discovery_orders(self):
        def order(word):
            return tuple(dict.fromkeys(word))

        for word in product(range(3), repeat=7):
            kept = ()
            for label in word:
                kept = append(kept, label)
            self.assertEqual(set(kept), set(word))
            self.assertEqual(order(kept), order(word))
            self.assertEqual(order(kept[::-1]), order(word[::-1]))
            self.assertEqual(kept[-1], word[-1])
            self.assertLessEqual(len(kept), 2 * len(set(kept)))

    def test_deleting_interior_successes_biases_the_draw(self):
        joint = raw((1, 1), 1, 3, (2, 1))
        row = joint[0, 0, 1]
        self.assertEqual(sum(row), F(1, 36))
        self.assertEqual(row[0] / sum(row), F(4, 5))
        # A retained zero succeeds with probability one half. A terminal zero always wins.
        naive = sum(
            sum(prob) * (1 - F(1, 2) ** word.count(0) if word[-1] else 1)
            for word, prob in joint.items()
        )
        self.assertEqual(naive, F(21, 32))
        self.assertEqual(naive - sum(v[0] for v in joint.values()), -F(1, 96))


if __name__ == "__main__":
    unittest.main()
