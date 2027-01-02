"""Small exact tests with a direct ticket process and ordered releases."""

import math
import unittest
from fractions import Fraction as F
from itertools import product

from support import condition


def support_law(prior, s, k):
    """Visit the current set until a new label arrives or the list stops."""
    p = [F(a, sum(prior)) for a in prior]
    live = [F(0)] * (1 << len(p))
    live[0] = F(1)
    for _ in range(k):
        done = [F(0)] * len(live)
        for mask in range(len(live)):
            seen = sum(w for i, w in enumerate(p) if mask & (1 << i))
            visits = live[mask] / (1 - (1 - s) * seen)
            for i, w in enumerate(p):
                after = mask | (1 << i)
                done[after] += s * w * visits
                if after != mask:
                    live[after] += (1 - s) * w * visits
        live = done
    return live


def laws(prior, low, high, k, factors):
    for mask, prob in enumerate(support_law(prior, F(low, high), k)):
        if mask:
            answers = {i: m for i, m in enumerate(factors) if mask & (1 << i)}
            law = condition(prior, low, high, k, answers)
            yield mask, prob, law


def ordered(prior, low, high, factors, pilot, row):
    """Apply the original release at each outside ticket, with a forced last release."""
    b = sum(prior[i] for i in pilot)
    d = sum(prior) - b
    a = sum(prior[i] * factors[i] for i in pilot)
    g = high * d + low * b
    outside = [i for i in row if i not in pilot]
    left = rest = F(1)
    out = [F(0)] * len(prior)
    for t, i in enumerate(outside, 1):
        m = factors[i]
        r = F(g * (high - m), (a + high * d) * (high - low))
        keep = left * r if t < len(outside) else F(0)
        paid = (left - keep) * F(g * m, high * (a + d * m))
        out[i] += paid
        rest -= paid
        left = keep
    for i in pilot:
        out[i] += rest * F(prior[i] * factors[i], a)
    return out


def winner_mass(mask, highs, s):
    """Joint probability of exactly this set and a high winner in the three-action example."""
    joint = F(0)
    for t in range(1, 8):
        if t & ~mask:
            continue
        count = t.bit_count()
        high = (t & highs).bit_count()
        # Conditional on every ticket lying in t, the first high always wins.
        chance = s * count / (3 - (1 - s) * count)
        win = F(high, count) / (1 - (1 - s) * (count - high) / 3)
        joint += (-1) ** (mask.bit_count() - count) * chance**4 * win
    return joint


class SupportTests(unittest.TestCase):
    def test_probability_and_posterior_mean(self):
        prior = (1, 7, 3, 11, 2)
        factors = (2, 9, 7, 2, 4)
        z = sum(a * b for a, b in zip(prior, factors, strict=True))
        for k in (2, 3, 4, 9):
            mean = [F(0)] * len(prior)
            total = F(0)
            for mask, prob, law in laws(prior, 2, 9, k, factors):
                self.assertEqual(set(law), {i for i in range(5) if mask & (1 << i)})
                self.assertEqual(sum(law.values()), 1)
                self.assertGreaterEqual(min(law.values()), 0)
                for i, w in law.items():
                    self.assertIsInstance(w, F)
                    mean[i] += prob * w
                total += prob
            self.assertEqual(total, 1)
            self.assertEqual(mean, [F(a * factors[i], z) for i, a in enumerate(prior)])

    def test_direct_ordered_paths_with_exact_tail(self):
        prior = (2, 5, 3)
        low, high, k = 255, 257, 3
        factors = (255, 257, 256)
        s = F(low, high)
        gaps = {}
        for mask, prob, law in laws(prior, low, high, k, factors):
            gaps[mask] = [prob * law.get(i, 0) for i in range(3)]
        # Exhaust every pilot set and every held sequence through five tickets.
        for h, p in enumerate(support_law(prior, s, k - 1)):
            if not p:
                continue
            pilot = {i for i in range(3) if h & (1 << i)}
            for length in range(1, 6):
                mass = p * s * (1 - s) ** (length - 1) / sum(prior) ** length
                for row in product(range(3), repeat=length):
                    mask = h | sum(1 << i for i in set(row))
                    weight = mass * math.prod(prior[i] for i in row)
                    result = ordered(prior, low, high, factors, pilot, row)
                    for i, v in enumerate(result):
                        gaps[mask][i] -= weight * v
        residuals = [v for row in gaps.values() for v in row]
        self.assertGreaterEqual(min(residuals), 0)
        self.assertEqual(sum(residuals), (1 - s) ** 5)

    def test_two_action_floor_and_strict_gain(self):
        # A singleton forces its own return. The mean on the pair follows by subtraction.
        for prior, factors, k in (((1, 1), (1, 2), 4), ((3, 7), (2, 1), 2)):
            a, b = (F(p, 2 * sum(prior) - p) ** k for p in prior)
            c = 1 - a - b
            w, z = (p * m for p, m in zip(prior, factors, strict=True))
            value = F(z - w, z + w)
            both = condition(prior, 1, 2, k, dict(enumerate(factors)))
            self.assertEqual(both[1] - both[0], (value + a - b) / c)
            floor = a * (1 + value) ** 2 + b * (1 - value) ** 2
            floor += (a * (1 + value) - b * (1 - value)) ** 2 / c
            loss = sum(
                p * (law.get(1, 0) - law.get(0, 0) - value) ** 2
                for _, p, law in laws(prior, 1, 2, k, factors)
            )
            self.assertEqual(loss, floor)
        both = condition((1, 1), 1, 2, 4, {0: 1, 1: 2})
        self.assertEqual(both[1], F(53, 79))
        self.assertLess(F(2, 3), both[1])
        self.assertLess(both[1], F(17, 25))

    def test_counts_still_vary_on_one_support(self):
        # With k+1 tickets, exactly one list is long. Enumerate its index and the rare ticket.
        prior, factors = (3, 7, 11), (5, 7)
        for k in (2, 3, 4):
            means = []
            for rare in (0, 1):
                total = F(0)
                for long in range(k):
                    for place in range(k + 1):
                        word = [1 - rare] * (k + 1)
                        word[place] = rare
                        cut = 2 if long == 0 else 1
                        result = ordered(
                            prior, 2, 9, factors, set(word[cut:]), word[:cut]
                        )
                        total += result[0]
                means.append(total / (k * (k + 1)))
            self.assertGreater(means[0], means[1])

    def test_three_action_reversal(self):
        for low, high in ((1, 2), (6_171_993, 45_605_201)):
            s = F(low, high)
            for n in (1, 2):
                highs = (1 << n) - 1
                factors = (high,) * n + (low,) * (3 - n)
                target = n / (n + (3 - n) * s)
                winner = anchor = mean = F(0)
                for mask, prob, law in laws((1, 1, 1), low, high, 4, factors):
                    joint = winner_mass(mask, highs, s)
                    mean += joint
                    winner += 4 * prob * (joint / prob - target) ** 2
                    anchor += (
                        4 * prob * (sum(law.get(i, 0) for i in range(n)) - target) ** 2
                    )
                self.assertEqual(mean, target)
                if n == 1:
                    self.assertLess(winner, anchor)
                else:
                    self.assertLess(anchor, winner)

    def test_only_unseen_prior_mass_matters(self):
        scores = {0: 4, 1: 5}
        expected = condition((1, 2, 3, 4), 3, 7, 4, scores)
        self.assertEqual(condition((1, 2, 7), 3, 7, 4, {1: 5, 0: 4}), expected)
        self.assertEqual(condition((5,), 3, 7, 3, {0: 4}), {0: F(1)})

    def test_rare_support(self):
        prior = (10**15, 1, 3, 2, 1)
        a, b = 6_171_993, 45_605_201
        paid = {1: a, 2: b, 3: 2**24, 4: a}
        law = condition(prior, a, b, 4, paid)
        self.assertEqual(sum(law.values()), 1)
        self.assertGreater(min(law.values()), 0)
        larger = tuple(7 * p for p in prior)
        self.assertEqual(condition(larger, a, b, 4, paid), law)

    def test_invalid_inputs(self):
        for args in (
            ((), 1, 2, 2, {}),
            ((1,), 1, 2, 2, {}),
            ((1, 0), 1, 2, 2, {0: 2}),
            ((1,), 0, 2, 2, {0: 2}),
            ((1,), 2, 2, 2, {0: 2}),
            ((1,), 1, 2, 1, {0: 2}),
            ((1,), 1, 2, 2, {1: 2}),
            ((1,), 1, 2, 2, {0: 3}),
            ((1,), 1, 2, 2, {0: 1.0}),
            ((1,) * 13, 1, 2, 2, dict.fromkeys(range(13), 1)),
        ):
            with self.assertRaises(ValueError):
                condition(*args)


if __name__ == "__main__":
    unittest.main()
