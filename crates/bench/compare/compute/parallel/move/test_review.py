"""Offline checks of the candidate laws, prices, and selection bias."""

import itertools
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import review as r


def brute(order, p, k, forced=()):
    total = sum(p)
    out = [Fraction(0)] * len(p)
    for draws in itertools.product(range(len(p)), repeat=k):
        i = next(i for i in order if i in forced or i in draws)
        mass = Fraction(1)
        for x in draws:
            mass *= Fraction(p[x], total)
        out[i] += mass
    return out


class Checks(unittest.TestCase):
    def test_factor(self):
        self.assertEqual(r.factor(0), 2**24)
        self.assertEqual(r.HIGH * 3, 136815603)
        self.assertEqual(r.LOW, 6171993)

    def test_iid(self):
        p = [7, 2, 3]
        for order in itertools.permutations(range(3)):
            for k in (1, 2, 4):
                for forced in ((), (1,), (2, 0)):
                    law = r.best(order, p, k, forced)
                    for x, y in zip(law, brute(order, p, k, forced), strict=True):
                        self.assertLess(
                            abs(Fraction(x, r.GRID) - y), Fraction(1, r.GRID)
                        )

    def test_tickets(self):
        # A lower ticket ends the list, and an upper-only ticket continues.
        # Solve the finite recursion on paid sets by removing repeated labels.
        p = [4, 2, 1]
        total = sum(p) * r.HIGH

        def one(mask):
            repeat = sum(p[i] for i in range(3) if (1 << i) & mask) * (r.HIGH - r.LOW)
            out = [Fraction(0)] * 8
            for i, x in enumerate(p):
                after = mask | (1 << i)
                out[after] += Fraction(x * r.LOW, total - repeat)
                if after != mask:
                    for j, z in enumerate(one(after)):
                        out[j] += z * Fraction(x * (r.HIGH - r.LOW), total - repeat)
            return out

        single = one(0)
        sets = [Fraction(1)] + [Fraction(0)] * 7
        for _ in range(r.K):
            out = [Fraction(0)] * 8
            for i, x in enumerate(sets):
                for j, y in enumerate(single):
                    out[i | j] += x * y
            sets = out
        self.assertEqual(sum(sets), 1)
        self.assertEqual(r.bill(p), sum(i.bit_count() * x for i, x in enumerate(sets)))
        for order in itertools.permutations(range(3)):
            for forced in ((), (0,)):
                exact = [Fraction(0)] * 3
                for mask, z in enumerate(sets[1:], 1):
                    exact[next(i for i in order if i in forced or mask & (1 << i))] += z
                for x, y in zip(r.best(order, p, None, forced), exact, strict=True):
                    self.assertLess(abs(Fraction(x, r.GRID) - y), Fraction(1, r.GRID))

    def test_lower_stop_and_first_acceptance(self):
        # Even at the upper bound, all lists run to their first lower ticket.
        # With equal priors every list returns its first label, regardless of length.
        p = [1, 1]
        upper = r.policies(p, [r.UNIT, r.UNIT])
        lower = r.policies(p, [-r.UNIT, -r.UNIT])
        absent = Fraction(r.LOW, r.HIGH + r.LOW) ** r.K
        self.assertEqual(upper["Paid"].payment, 2 * (1 - absent))
        self.assertEqual(upper["Paid"], lower["Paid"])
        self.assertGreater(upper["Paid"].payment, 2 * (1 - Fraction(1, 2) ** r.K))
        self.assertEqual(upper["Returned"].law[1], r.GRID // 2**r.K)
        self.assertEqual(upper["Paid"].law[1], int(absent * r.GRID))

    def test_matched(self):
        p = [8, 4, 1, 2]
        b = r.bill(p)
        for weights, target in ((p, b), ([0, 4, 1, 2], b - 1)):
            k, frac = r.count(weights, target)

            def cost(n, weights=weights):
                return sum(
                    1 - Fraction(sum(weights) - x, sum(weights)) ** n for x in weights
                )

            self.assertEqual((1 - frac) * cost(k) + frac * cost(k + 1), target)

        rank = [0, 1, 3, 2]
        h, c, frac = r.prefix(p, rank, b)
        self.assertEqual(c + frac * Fraction(sum(p) - p[rank[h]], sum(p)) ** r.K, b)
        data = r.policies(p, [0, -1, r.UNIT, 2])
        for rule in r.CANDIDATES:
            self.assertEqual(data[rule].payment, b)
        self.assertGreater(data["Returned+"].payment, b)
        self.assertGreaterEqual(data["Surface+"].payment, data["Returned+"].payment)

    def test_budget_domain(self):
        for budget in (0, 3):
            with self.assertRaisesRegex(ValueError, "payment"):
                r.policies([1, 1], [0, 0], budget=budget)

    def test_batch(self):
        p = list(range(10, 0, -1))
        q = [0] * 9 + [r.UNIT]
        rules = r.policies(p, q, batch=Fraction(19, 2))
        self.assertEqual(rules["Batch"].law[-1], r.GRID // 2)
        self.assertEqual(rules["Top9"].law[-1], 0)
        self.assertEqual(rules["Top10"].law[-1], r.GRID)
        self.assertGreater(rules["Surface+"].waves, 1)

    def test_certificates(self):
        for p in ([1], [1, 1, 1], [1, 7, 1], [r.HIGH, r.LOW], [r.LOW, r.HIGH]):
            all_modes = set()
            for q in itertools.product((-r.UNIT, 0, r.UNIT), repeat=len(p)):
                rules = r.policies(p, q)
                single = rules["PostWave"]
                self.assertLessEqual(rules["PostSerial"].payment, single.payment)
                all_modes.add(single.law.index(r.GRID))
                for row in rules.values():
                    self.assertEqual(sum(row.law), r.GRID)
                    self.assertGreaterEqual(min(row.law), 0)
            self.assertEqual(
                single.payment, 0 if len(all_modes) == 1 else len(all_modes)
            )

    def test_serial_order_can_cost_an_extra_query(self):
        rules = r.policies([5, 4], [-r.UNIT, -r.UNIT])
        self.assertEqual(rules["PostSerial"].payment, 2)
        # Revealing the rival first would settle the mode from the leader's lower bound.
        self.assertGreater(5 * r.LOW, 4 * r.LOW)
        self.assertLess(5 * r.LOW, 4 * r.HIGH)

    def test_ties_and_protection(self):
        stats = dict(r.analyze([1, 1, 7], [0, 0, 0]))
        self.assertTrue(all(v["hit"] == 1 for v in stats.values()))
        data = dict(r.analyze([6, 4, 1], [0, -r.UNIT // 10, -r.UNIT]))
        for name in ("Head", "Last", "TailB", "Paid+", "Returned+", "PostWave"):
            self.assertEqual(data[name]["loss"], 0)
        self.assertGreater(data["Returned"]["loss"], data["Returned"]["severe"])
        self.assertGreater(data["Returned"]["severe"], 0)

    def test_selection_bias(self):
        # One accurately scored move has true value 1/4. Each other move has
        # true value zero and an independent, unbiased estimate of plus or minus 1/2.
        for k in range(1, 7):
            scores = [max((1,) + x) for x in itertools.product((-2, 2), repeat=k - 1)]
            self.assertEqual(sum(scores), 2**k - 1)
            self.assertEqual(scores.count(1), 1)

    def test_inventory(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(ValueError, "inventory"):
                r.menus(Path(path))
            for line in (r.ROOT / "records.sha256").read_text().splitlines():
                (Path(path) / line.split()[1]).write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                r.menus(Path(path))


if __name__ == "__main__":
    unittest.main()
