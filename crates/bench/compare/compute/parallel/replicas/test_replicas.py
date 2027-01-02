"""Small independent sums, analytical checks, and table regressions."""

import csv
import hashlib
import unittest
from fractions import Fraction as F
from itertools import product
from math import comb, cos, exp, expm1, factorial, fsum, pi, prod
from pathlib import Path

from compare import CAPS, LAWS, RATES, divisors, optimum
from integral import atoms, cell, moments, population, required

HERE = Path(__file__).resolve().parent


def integral(k, m, power=0, lower=F(0)):
    """Integrate a binomial likelihood times x**power by expanding (1-x)."""
    total = F(0)
    for j in range(m - k + 1):
        order = k + power + j + 1
        total += (-1) ** j * comb(m - k, j) * (1 - lower**order) / order
    return total * comb(m, k)


def independent(law, rate, m):
    if law == "Noise":
        yield 0.5, exp(rate / 2), 1, 1, 1
        for coin in product((0, 1), repeat=m):
            k = sum(coin)
            yield 0.5 * (3 / 8) ** k * (5 / 8) ** (m - k), exp(rate * k / m), 0, 0, 0
    else:
        for k in range(m + 1):
            mass = integral(k, m)
            yield (
                float(mass),
                exp(rate * k / m),
                float(integral(k, m, 1) / mass),
                float(integral(k, m, 2) / mass),
                float(integral(k, m, lower=F(1, 2)) / mass),
            )


def direct(law, rate, m, n):
    # Sum over ordered count vectors and all diagonal and cross terms.
    totals = [0.0] * 4
    for batch in product(independent(law, rate, m), repeat=n):
        chance = prod(a[0] for a in batch)
        weights = [a[1] for a in batch]
        denominator = sum(weights)
        for i, a in enumerate(batch):
            totals[0] += chance * a[1] * a[2] / denominator
            totals[2] += chance * a[1] * a[4] / denominator
            for j, b in enumerate(batch):
                coef = chance * a[1] * b[1] / denominator**2
                totals[1] += coef * (a[3] if i == j else a[2] * b[2])
                totals[3] += coef * (a[4] if i == j else a[4] * b[4])
    return totals


class Checks(unittest.TestCase):
    def test_direct(self):
        for law, rate, (m, n) in product(LAWS, RATES, [(1, 4), (2, 3), (3, 2), (3, 1)]):
            reference = direct(law, rate, m, n)
            for mesh in (4, 8):
                actual = moments(atoms(law, rate, m), n, rate, mesh=mesh)
                for a, b in zip(reference, actual, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-10)

    def test_integration_bounds(self):
        theta = 1.4
        for mesh, k in product((4, 8), (1, 2)):
            alias = 2 / cos(theta) ** k / expm1(2 * pi * theta * mesh)
            self.assertLess(alias + exp(-40) + (1 + exp(4)) * exp(-exp(4)), 5e-14)

    def test_population(self):
        for rate, m in product(RATES, (1, 2, 8, 32, 128, 2048)):
            mu, c, _ = population(atoms("Noise", rate, m))
            odds = ((5 + 3 * exp(rate / m)) / 8) ** m / exp(rate / 2)
            self.assertAlmostEqual(mu, 1 / (1 + odds), delta=1e-12)
            self.assertEqual(mu < 0.5, exp(rate / (2 * m)) > 5 / 3)
            self.assertTrue(1 - 1e-12 <= c <= exp(rate))
            u = population(atoms("Slope", rate, m))[0]
            self.assertLessEqual(u, (m + 1) / (m + 2) + 1e-12)

    def test_group(self):
        for rate, n in product(RATES, (1, 2, 8, 32, 128)):
            z = exp(rate)
            expected = fsum(
                comb(n, k) / 2**n * (2 * k * z + n - k) / (3 * (k * z + n - k))
                for k in range(n + 1)
            )
            x = cell("Slope", rate, n, 1)
            self.assertAlmostEqual(x["mean"], expected, delta=1e-12)
            self.assertLessEqual(x["mean"], min(n / (n + 1), 2 / 3) + 1e-12)

    def test_noise_reversal(self):
        # Three candidate outcomes with probabilities 8/16, 3/16 and 5/16.
        # Certify sign of upper mass minus 1/2 with rational bounds on exp(4).
        n = 128
        lo = sum(F(4**j, factorial(j)) for j in range(24))
        hi = lo + F(4**24, factorial(24)) / (1 - F(4, 25))
        win = 0
        moments1 = []
        moments2 = []
        for k in range(n + 1):
            for j in range(n - k + 1):
                rest = n - k - j
                count = comb(n, k) * comb(n - k, j) * 8**k * 3**j * 5**rest
                if k * lo > j * hi**2 + rest:
                    win += count
                else:
                    self.assertLess(k * hi, j * lo**2 + rest)
                x = k * exp(4) / (k * exp(4) + j * exp(8) + rest)
                moments1.append(count / 16**n * x)
                moments2.append(count / 16**n * x**2)
        observed = cell("Noise", 8, n, 1)
        self.assertAlmostEqual(observed["mean"], fsum(moments1), delta=1e-12)
        self.assertAlmostEqual(
            observed["sd"] ** 2 + observed["mean"] ** 2, fsum(moments2), delta=1e-12
        )
        p = win / 16**n
        self.assertAlmostEqual(p, 8.754440405349452e-11, delta=1e-24)
        self.assertLessEqual(observed["risk_lower"], 1 - p)
        self.assertGreaterEqual(observed["risk_upper"], 1 - p)

    def test_one_candidate(self):
        for law, m in product(LAWS, (1, 2, 8, 128)):
            x = cell(law, 16, m, m)
            self.assertAlmostEqual(x["mean"], 0.5)
            self.assertAlmostEqual(x["sd"] ** 2, 1 / 12 if law == "Slope" else 1 / 4)
            self.assertEqual((x["risk_lower"], x["risk_upper"]), (0.5, 0.5))

    def test_failure_cases(self):
        self.assertGreater(cell("Noise", 8, 2, 1)["mean"], 0.5)
        self.assertLess(cell("Noise", 8, 128, 1)["mean"], 0.05)
        self.assertLess(cell("Slope", 2, 8, 1)["rmse"], cell("Slope", 2, 8, 2)["rmse"])
        self.assertEqual(required(0, 0.0625), 25)
        self.assertIsNone(required(0.05, 0.01))
        self.assertEqual(required(0.05, 0), 1)
        self.assertEqual(optimum({2: 0.1, 1: 0.1 + 1e-11}), 1)
        with self.assertRaises(ValueError):
            cell("Noise", 8, 8, 3)

    def test_design(self):
        lock = hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest()
        self.assertEqual(
            lock, "af3a3a3775ec03dc6497c847a240dae2c5a36cae5b45d69783c5a629625060c9"
        )
        table = list(
            csv.DictReader(
                (HERE / "choices.tsv").read_text().splitlines(), delimiter="\t"
            )
        )
        for row, key in zip(table, product(LAWS, RATES, CAPS), strict=True):
            b = key[-1]
            self.assertEqual((row["law"], int(row["rate"]), int(row["B"])), key)
            self.assertIn(int(row["Local_m"]), divisors(b))
            for method in ("Square", "Cube", "Group", "Twins", "Shared"):
                self.assertLessEqual(
                    float(row["Local_rmse"]), float(row[method + "_rmse"]) + 1e-10
                )
        self.assertEqual(sum(len(divisors(b)) for b in CAPS) * 6, 252)


if __name__ == "__main__":
    unittest.main()
