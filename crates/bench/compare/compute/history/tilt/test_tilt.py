"""Pure arithmetic. No archived labels, model runtime, or statistical draws."""

import math
import unittest
from collections import Counter
from fractions import Fraction as Q
from itertools import product

import projection as p
import screen as s


def weighted(rows):
    avg = sum(prob * x for prob, x in rows)
    return avg, sum(prob * (x - avg) ** 2 for prob, x in rows)


class Projection(unittest.TestCase):
    def test_offsets(self):
        for shift, fixed, routed in (
            (Q(0), Q("-0.0004"), Q("-0.009969475")),
            (Q(".55"), Q(".0326"), Q(".0038336")),
        ):
            rows = [
                (Q(1, 2), Q(a, 100) + shift, Q(b, 100) + shift)
                for a, b in ((20, 0), (29, 43))
            ]
            self.assertEqual(p.shift(shift, 2), fixed)
            self.assertEqual(p.shift(shift, 4), routed)
            for rule, expected in (
                ("Fixed2", fixed),
                ("Random", routed),
                ("Pair", Q(".03")),
            ):
                law = s.evidence(rows, rule)
                self.assertEqual(sum(k * v for k, v in law.items()), expected)

    def test_exact_links(self):
        (a, b), (c, d), (e, f) = [p.exp_bounds(Q(i, 100)) for i in (40, 58, 86)]
        self.assertLess(b - 1 + d - e, 0)
        self.assertGreater((a - 1) * p.exp_bounds(Q(11, 10))[0] + c - f, 0)
        # With equal mixing, local normalization preserves the larger gap here.
        self.assertGreater(
            p.logistic_bounds(Q(".40"))[0], p.logistic_bounds(Q(".28"))[1]
        )
        positive = p.logistic_bounds(2)[1]
        negative = 1 - p.logistic_bounds(Q(".9"))[0]
        self.assertLess((positive + 2 * negative) / 3, Q(1, 2))
        self.assertGreater(p.logistic_bounds(Q(1, 15))[0], Q(1, 2))

    def test_gradient(self):
        logits = [0.7, -0.3, 0.2]
        ref = [0.1, 0.3, 0.6]
        r = [0.32, 0.85, 0.07]
        tau = 0.4

        def policy(values):
            w = list(map(math.exp, values))
            return [a / sum(w) for a in w]

        def objective(values):
            w = policy(values)
            return sum(
                x * (tau * math.log(x / b) - y)
                for x, b, y in zip(w, ref, r, strict=True)
            )

        q = policy(logits)
        target = p.label(q, ref, tau, 0.1, r)
        shifted = p.label(q, ref, tau, 0.1, [y + 0.1 for y in r])
        single = [p.label(q, ref, tau, 0.1, [v], i) for i, v in enumerate(r)]
        alpha = 1 / (1 + tau * math.log(10))
        for j, x in enumerate(q):
            hi, lo = logits.copy(), logits.copy()
            hi[j] += 1e-5
            lo[j] -= 1e-5
            diff = (objective(hi) - objective(lo)) / 2e-5
            self.assertAlmostEqual((x - target[j]) / alpha, diff, 9)
            self.assertAlmostEqual(
                sum(q[i] * single[i][j] for i in range(3)), target[j], 14
            )
            self.assertAlmostEqual(shifted[j], target[j], 14)
        for row in single:
            self.assertGreaterEqual(min(row), 0)
            self.assertAlmostEqual(sum(row), 1)

    def test_state_scaling(self):
        gradients = []
        global_floor = []
        for rewards in ([0.41, 0.59], [0.65, 0.35, 0.50]):
            n = len(rewards)
            u = [1 / n] * n
            for floor, items in ((1 / n, gradients), (1 / 3, global_floor)):
                target = p.label(u, u, 0.5, floor, rewards)
                items.append(target[0] - target[1])
        self.assertLess(sum(gradients), 0)
        self.assertGreater(sum(global_floor), 0)
        for q, prior in (([1, 0], [0.5, 0.5]), ([0.5, 0.5], [1, 0])):
            with self.assertRaisesRegex(ValueError, "support"):
                p.label(q, prior, 0.5, 0.1, [0, 1])
        with self.assertRaisesRegex(ValueError, "reward"):
            p.label([0.1, 0.9], [0.1, 0.9], 0, 0.1, [-1], 0)
        # A negative signed advantage at a rare sampled action can exhaust its mass.
        self.assertLess(0.1 - (1 - 0.1), 0.0)

    def test_stale(self):
        old, new = 0.2, 0.8
        r = 0.25
        target = p.label([old, 1 - old], [0.5, 0.5], 0, 0.5, [r], 0)[0]
        stale = new - target
        weighted = r * (new - 1)
        self.assertAlmostEqual(stale - weighted, (1 - r) * (new - old))
        self.assertGreater(stale, 0)
        self.assertLess(weighted, 0)


class Budget(unittest.TestCase):
    def test_variance(self):
        # Each row lists the two equiprobable payoffs of each action.
        laws = (((0, Q(1, 4)), (0, 1)), ((Q(1, 2), Q(1, 2)), (Q(1, 4), Q(3, 4))))
        means = []
        gaps = []
        noise = []
        one = []
        independent = []
        balanced = {1: [], 2: []}
        for a, b in laws:
            x, v = weighted([(Q(1, 2), r) for r in a])
            y, w = weighted([(Q(1, 2), r) for r in b])
            means.append((x + y) / 2)
            gaps.append(x - y)
            noise.append(v + w)
            draws = [(1, z) for z in a] + [(-1, z) for z in b]
            one.extend((Q(1, 8), 2 * sign * (r - Q(1, 2))) for sign, r in draws)
            independent.extend(
                (Q(1, 32), (x - y) * (u - v))
                for (x, u), (y, v) in product(draws, repeat=2)
            )
            for m, items in balanced.items():
                for draws in product(*([a] * m + [b] * m)):
                    items.append(
                        (Q(1, 2 * 4**m), Q(sum(draws[:m]) - sum(draws[m:]), m))
                    )
        gap, var = weighted([(Q(1, 2), d) for d in gaps])
        s2 = sum(noise) / 2
        estimates = [
            (one, 1, var + 2 * sum((b - Q(1, 2)) ** 2 for b in means) + 2 * s2),
            (independent, 2, 2 * var + sum(d * d for d in gaps) + 4 * s2),
        ]
        estimates.extend(
            (values, 2 * m, 2 * m * var + 2 * s2) for m, values in balanced.items()
        )
        for items, count, expected in estimates:
            center, v = weighted(items)
            self.assertEqual(center, gap)
            self.assertEqual(count * v, expected)

    def test_slots(self):
        for name in ("Contrast", "Offset"):
            exact = Counter()
            for prob, a, b in s.states(name):
                for route in product([0, 1], repeat=4):
                    w = [Q(1), Q(1)]
                    for i in route:
                        w[i] *= Q(1, 2) + (a, b)[i]
                    exact[w[0] - w[1]] += prob / 16
            self.assertEqual(exact, s.evidence(s.states(name), "Random"))

    def test_information(self):
        total = 0
        for law, n, rule, k, accuracy, ties, ceiling in s.comparisons():
            total += 1
            self.assertTrue(0 <= accuracy <= ceiling <= 1)
            self.assertTrue(0 <= ties <= 1)
            if law == "Contrast":
                if rule in ("One", "Pair", "Fixed2", "Fixed4"):
                    self.assertEqual(accuracy, s.likelihood(k))
                if rule == "One":
                    self.assertEqual(ceiling, accuracy)
            elif rule == "One":
                mass = sum(math.comb(n, i) for i in range(n // 4 + 1, n + 1))
                self.assertEqual(
                    accuracy, Q(2 * mass + math.comb(n, n // 4), 2 ** (n + 1))
                )
            elif rule in ("Pair", "Fixed2", "Fixed4"):
                self.assertEqual(accuracy, 1)
        self.assertEqual(total, 36)


if __name__ == "__main__":
    unittest.main()
