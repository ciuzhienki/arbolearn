"""Cross two set recurrences and test the precise scope of the scalar floor."""

import random
import sys
import unittest
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

from exact import support
from positive import bits, condition

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gradients"))
# isort: split
from bounded.floor import solve


def events(p, lo, hi, k):
    exact = {}
    for size in range(1, len(p) + 1):
        for ids in combinations(range(len(p)), size):
            seen = sum(p[i] for i in ids)
            f = F(lo * seen, lo * seen + hi * (sum(p) - seen)) ** k
            mask = frozenset(ids)
            prob = f - sum(a for b, a in exact.items() if b <= mask)
            exact[mask] = prob
            yield mask, prob


class SetTests(unittest.TestCase):
    def test_each_immediate_predecessor(self):
        self.assertEqual(list(bits(13)), [(0, 12), (2, 9), (3, 5)])

    def test_positive_recurrence(self):
        rng = random.Random(755)
        for k in range(2, 6):
            for n in range(1, 6):
                lo = rng.randrange(1, 17)
                hi = lo + rng.randrange(1, 127)
                p = [rng.randrange(1, 10**7) for _ in range(n)]
                m = [rng.choice((lo, hi, rng.randint(lo, hi))) for _ in p]
                vector = [0] * n
                for mask, chance in events(p, lo, hi, k):
                    answers = {j: m[j] for j in mask}
                    request = (p, lo, hi, k, answers)
                    got = condition(*request, rational=True)
                    ref = support.condition(*request)
                    self.assertEqual(got, ref)
                    fast = condition(*request)
                    for i in mask:
                        vector[i] += chance * got[i]
                        self.assertLess(abs(float(ref[i]) - fast[i]), 2e-14)
                w = [a * b for a, b in zip(p, m, strict=True)]
                self.assertEqual(vector, [F(a, sum(w)) for a in w])

    def test_binary_limit(self):
        for p in ([1, 1], [23, 1], [1, 37]):
            for m in ([1, 5], [3, 3], [4, 1]):
                for k in (2, 3, 4):
                    q = [71, -55]
                    result = solve(p, q, m, 1, 5, k)
                    risk = F(0)
                    for mask, prob in events(p, 1, 5, k):
                        y = condition(
                            p, 1, 5, k, {i: m[i] for i in mask}, rational=True
                        )
                        value = sum(v * q[i] for i, v in y.items())
                        risk += prob * (value - result.mean) ** 2
                    self.assertEqual(risk, result.unbiased)

    def test_extreme_scales(self):
        n = 2**64 - 1
        for p in ([n - 5, 1, 2, 1, 1], [1, 1, 1, 1, n - 4]):
            for lo in (1, n - 1):
                answers = {0: lo, 1: n, 2: lo, 3: n}
                exact = support.condition(p, lo, n, 4, answers)
                fast = condition(p, lo, n, 4, answers)
                for i in answers:
                    self.assertLess(abs(fast[i] - float(exact[i])), 2e-14)
        # The event of seeing just these rare actions has tiny probability.
        for lo in (1, n - 1):
            p = [1] * 12 + [n - 12]
            result = condition(p, lo, n, 4, dict.fromkeys(range(12), n))
            for value in result.values():
                self.assertAlmostEqual(value, 1 / 12, places=14)

    def test_ticket_count_switch_bias(self):
        # With four one-ticket lists the pilot contains both labels except when a unique label is held.
        both = condition([1, 1], 1, 2, 4, {0: 1, 1: 2}, rational=True)[1]
        self.assertEqual(both, F(53, 79))
        one_high = (1 + 3 * F(2, 3)) / 4
        three_high = (F(1, 2) + 3 * F(2, 3)) / 4
        short = (4 * one_high + 6 * F(2, 3) + 4 * three_high) / 14
        self.assertEqual(short, F(19, 28))
        event = F(1, 2) ** 4 * F(14, 16)
        self.assertEqual(event * (both - short), F(-17, 40448))

    def test_contract(self):
        for lo, hi, k, answers in [
            (0, 2, 3, {0: 1}),
            (2, 2, 2, {0: 2}),
            (1, 2, 1, {0: 1}),
            (1, 2, 2, {}),
            (1, 2, 2, {2: 2}),
            (1, 2, 2, {0: 9}),
            (1, 2, 2, {0: 1.0}),
            (1, 2, 2, {-1: 1}),
        ]:
            with self.assertRaises(ValueError):
                condition([1, 3], lo, hi, k, answers)
        with self.assertRaises(ValueError):
            condition([1] * 13, 1, 2, 4, dict.fromkeys(range(13), 1))


if __name__ == "__main__":
    unittest.main()
