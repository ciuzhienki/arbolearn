"""Independent count, allocation, charge, and first-passage checks."""

import math
import sys
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path

from allocation import expansion, halves, level_bound, split, uncapped_degree
from exact import (
    CAPS,
    LAWS,
    PENALTIES,
    PRICES,
    binomial,
    grid,
    laws,
    moments,
    tables,
)
from simulate import NAMES, Simulator, estimate, uncapped, value


def previous_reference():
    path = Path(__file__).resolve().parents[1] / "conditional" / "conditional.py"
    spec = spec_from_file_location("conditional", path)
    reference = module_from_spec(spec)
    spec.loader.exec_module(reference)
    return reference


def enumerate_halves(t, budget, price, n=1):
    """List every feasible vector of counts, including every stopping level."""
    d = math.hypot(1, t) - t
    cost = price + n
    for m in range(1, budget // cost + 1):
        variance = level_bound(n, t) / m
        yield min(d / 2, 1 / (4 * n * t)) ** 2 + variance, (m,)
        for rest, others in enumerate_halves(t, budget - m * cost, price, 2 * n):
            yield variance + rest, (m, *others)


class TestStratified(unittest.TestCase):
    def test_power_and_fixed_agree(self):
        reference = previous_reference()
        self.enterContext(localcontext()).prec = 80
        for t in PENALTIES:
            for n, rows in tables(t, 32):
                for rule, row in rows.items():
                    for k, x in enumerate(row):
                        observed = value(rule, k, n, t)
                        self.assertAlmostEqual(observed, x, delta=1e-11)
                        if rule == "Paired":
                            expected = reference.corrected(k, n, Decimal(t))[0]
                            self.assertAlmostEqual(float(expected), x, delta=1e-11)

    def test_ordered_draws(self):
        for t in PENALTIES:
            for n, rows in tables(t, 4):
                for i, law in enumerate(LAWS.values()):
                    samples = []
                    for bits in product((0, 1), repeat=n):
                        p = sum(
                            mass
                            / 16
                            * math.prod((q if b else 16 - q) / 16 for b in bits)
                            for mass, q in law
                        )
                        samples.append((sum(bits), p))
                    for rule, row in rows.items():
                        integrated = moments(row, laws(n)[i])
                        full = [(value(rule, k, n, t), w) for k, w in samples]
                        mu = sum(x * w for x, w in full)
                        var = sum(w * (mu - x) ** 2 for x, w in full)
                        for a, b in zip(integrated, (mu, var), strict=True):
                            self.assertAlmostEqual(a, b, delta=1e-11)

    def test_binomial(self):
        for q in range(17):
            masses = binomial(511, q)
            self.assertAlmostEqual(math.fsum(masses), 1, delta=1e-13)
            mu = math.fsum(k * w for k, w in enumerate(masses))
            self.assertAlmostEqual(mu, 511 * q / 16, delta=1e-11)

    def test_halves_allocation(self):
        for t, b, a in product(PENALTIES, (9, 17, 23), (1, 3)):
            candidates = list(enumerate_halves(t, b, a))
            best = min(x for x, _ in candidates)
            expected = min(
                (v for x, v in candidates if x <= best + 1e-12),
                key=lambda v: (len(v), v[::-1]),
            )
            actual = halves(b, a, t)
            self.assertEqual(tuple(g.labels for g in actual.groups), expected)

    def test_split_allocation(self):
        for t, budget, price in product(PENALTIES, CAPS, PRICES):
            plan = split(budget, price, t)
            k = len(plan.groups)
            self.assertLessEqual(k * (price + k + 1), budget // 2)
            self.assertAlmostEqual(sum(g.weight for g in plan.groups), 1)
            self.assertTrue(all(g.labels > 0 for g in plan.groups))
            unspent = budget - plan.costs(price)[2]
            self.assertTrue(0 <= unspent < price + 2)
            if k > 1:
                self.assertLess((1 + t**2) ** (2 * (k - 1)), budget / (price + 2))
            self.assertTrue(
                (1 + t**2) ** (2 * k) >= budget / (price + 2)
                or (k + 1) * (price + k + 2) > budget / 2
            )

    def test_actual_charges(self):
        for b, a, t in product(CAPS, PRICES, PENALTIES):
            key = b, a, t, "Separate"
            plan = split(b, a, t)
            sim = Simulator(key, 1)
            estimate(plan, sim.open, t)
            self.assertEqual(plan.costs(a)[:3], (sim.labels, sim.signs, b - sim.budget))
        sim = Simulator((3, 1, 1, "Fair"), 0)
        sign = sim.open()
        sign()
        sign()
        with self.assertRaises(ArithmeticError):
            sign()
        with self.assertRaises(ArithmeticError):
            sim.open()

    def test_walk(self):
        # t = 3/4 gives an exact downward probability of 4/5.
        t = 0.75
        coeffs, _, d = expansion(t, 5)
        for j, coeff in enumerate(coeffs, 1):
            mass = 0
            for steps in product((False, True), repeat=2 * j - 1):
                stream = iter(steps)
                try:
                    z = uncapped_degree(stream.__next__)
                except StopIteration:
                    continue
                if z == j:
                    mass += Fraction(4**j, 5 ** (2 * j - 1))
            self.assertAlmostEqual(float(mass), float(coeff / d))
        walk = iter([False, True, True])
        signs = iter([True, False, False, True])
        x = uncapped(lambda: signs.__next__, walk.__next__, t)
        self.assertAlmostEqual(x, value("Power", 2, 4, t))
        self.assertIsNone(next(signs, None))


def audit():
    """Compare every count usable by the simulated plans and check risk bounds."""
    data = list(grid())
    for t in PENALTIES:
        active = {
            (g.rule, g.n)
            for key, plans, _ in data
            if key[2] == t
            for name in NAMES
            for g in plans[name].groups
        }
        largest = 0
        for n, rows in tables(t, max(n for _, n in active)):
            for rule, row in rows.items():
                if (rule, n) in active:
                    for k, x in enumerate(row):
                        largest = max(largest, abs(x - value(rule, k, n, t)))
        if largest > 1e-11:
            raise ArithmeticError("executable and analytic estimates differ")
        print(f"t={t} tables={len(active)} max_error={largest:.4g}")
    equal = restricted = losses = 0
    for (budget, price, t, law), plans, scores in data:
        h, _, _, width = plans["Split"].costs(price)
        m = plans["Equal"].costs(price)[0]
        equal += h == m
        restricted += (1 + t**2) ** width < budget / (price + 2)
        if h * scores["Split"].variance + 1e-11 < m * scores["Equal"].variance:
            raise ArithmeticError("conditional variance inequality failed")
        if law == "Separate":
            loss = scores["Split"].mse - 0.25 / (budget // (price + 1))
            if loss <= 0:
                raise ArithmeticError("one-sign advantage failed")
            losses += 1
    print(f"equal_labels={equal} cutoff_limited={restricted} one_sign_losses={losses}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--audit"]:
        audit()
    else:
        unittest.main()
