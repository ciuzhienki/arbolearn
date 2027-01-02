"""Additional checks of the integration window, independent of mesh refinement."""

import unittest
from dataclasses import replace
from itertools import product
from math import exp, fsum

from compare import CAPS, LAWS, RATES, divisors
from integral import atoms, integrand


def check_window(rows, n, rate):
    """Both endpoint tests and the analytic weight bounds are needed."""
    if not all(1 <= a.weight <= exp(rate) for a in rows):
        raise ValueError("weights outside the proven interval")
    for edge, step in ((-40 - rate, -0.25), (4, 0.25)):
        samples = [integrand(rows, n, edge + step * j) for j in range(5)]
        for values in zip(*samples):
            if not (0 <= values[0] < 5e-18 and 0 <= fsum(values[1:]) / 4 < 5e-18):
                raise ArithmeticError("tail contribution at the integration boundary")


class Window(unittest.TestCase):
    def test_all_counts(self):
        count = 0
        for law, rate, b in product(LAWS, RATES, CAPS):
            for m in divisors(b):
                check_window(atoms(law, rate, m), b // m, rate)
                count += 1
        self.assertEqual(count, 252)

    def test_invalid_scaling(self):
        row = atoms("Slope", 8, 1)[0]
        for weight in (0.99, exp(9)):
            with self.assertRaises(ValueError):
                check_window([replace(row, weight=weight)], 2, 8)


if __name__ == "__main__":
    unittest.main()
