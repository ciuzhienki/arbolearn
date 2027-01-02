"""Independent direct equations and deterministic checks of the coupling."""

import unittest
from fractions import Fraction as F
from math import prod

from feedback import COUPLED, NOISE, ORDINARY, Failure, Gaussian, kernel, refresh, score

D = F(99, 100)
B = F(9, 10)
EXIT = F(58, 100)


def direct(name, rate, d, rho, rewards, reset=None):
    """Use the detached label explicitly. The calculator uses collected coefficients."""
    z = x = frozen = 0.0
    n = 0
    for t, r in enumerate(rewards, 1):
        if t == reset:
            n, x = 0, z
        n += 1
        if name in COUPLED:
            beta = d if name == "D" else 0.9
            y = beta * x + (1 - beta) * z
            if name == "C" and d > beta:
                target = rho * ((d - beta) * z + beta * x)
            elif name == "Y":
                target = rho * d * y
            elif name == "Half":
                target = rho * d * (x + y) / 2
            else:
                target = rho * d * x
            z -= rate * (y - r - target)
        elif name == "Table":
            z = r / (1 - d * rho)
        else:
            z -= rate * (z - r - d * rho * (z if name == "Z" else frozen))
            if name == "Soft":
                frozen = (13 * frozen + 2 * z) / 15
            if (name == "H14" and t % 14 == 0) or (name == "H100" and t % 100 == 0):
                frozen = z
        x += (z - x) / n
    return z, x, frozen


class Coupling(unittest.TestCase):
    def test_gaussian_state_against_independent_unit_impulses(self):
        n = 19
        for name in COUPLED + ORDINARY + ("Table",):
            for discount, rho in ((0.99, 0.95), (0.8, -1)):
                for reset in (None, 12):
                    path = [0.1 if t < 11 else -0.1 for t in range(n)]
                    want = direct(name, 0.25, discount, rho, path, reset)
                    impulses = []
                    for j in range(n):
                        noise = [NOISE * (i == j) for i in range(n)]
                        impulses.append(direct(name, 0.25, discount, rho, noise, reset))
                    state = Gaussian()
                    coeff = kernel(name, 0.25, discount, rho)
                    for t, r in enumerate(path, 1):
                        if t == reset:
                            state.blend(1, 1)
                        clock = t if not reset or t < reset else t - reset + 1
                        state.step(coeff, r, clock, refresh(name, t))
                    for i in range(3):
                        self.assertAlmostEqual(state.mean[i], want[i], places=11)
                        for j in range(3):
                            total = sum(row[i] * row[j] for row in impulses)
                            self.assertAlmostEqual(state.cov[i][j], total, places=11)
        self.assertEqual(refresh("H100", 99), 0)
        self.assertEqual(refresh("H100", 100), 1)
        self.assertEqual(refresh("H100", 101), 0)

    def test_exact_persistent_root(self):
        # The largest X response on (0,10] and smallest C on [1,10].
        x, z, total = F(), F(), F()
        for t in range(1, 673):
            x += (1 - x) / (10 * t)
            z = D * z + (1 - D)
            total += z
            if t >= 252:
                self.assertLess(D * x, EXIT)
                self.assertGreater(D * total / t, EXIT)
        product = prod(1 - F(1, 10 * t) for t in range(1, 673))
        self.assertEqual(x, 1 - product)

    def test_direct_target_special_cases(self):
        k = B * (1 - D) / (1 - B)
        for z, x in ((2, -2), (3, 5), (-1, 1)):
            y = B * x + (1 - B) * z
            residual = y - ((D - k) * y + k * x)
            self.assertEqual(residual, (1 - D) * z)
        for rho in (1, -1):
            a, b, _, _ = kernel("C", 1, 0.99, rho)
            # At z=1 and x=-1, recover y minus target with zero reward.
            self.assertAlmostEqual(1 - (a - b), 0.01 if rho == 1 else -1.61)
        self.assertAlmostEqual(1 - kernel("Z", 1, 0.99, -1)[0], 1.99)
        self.assertEqual(kernel("C", 1, 0.8, -1), kernel("X", 1, 0.8, -1))

    def test_x_noise_and_first_update(self):
        for d in (0.95, 0.99):
            state = Gaussian()
            variance = 0.0
            for t in range(1, 672):
                state.step(kernel("X", 10, d, 1), 1 - d, t, 0)
                contraction = 1 - 10 * (1 - d) / t
                variance = variance * contraction**2 + (10 * NOISE / t) ** 2
                self.assertAlmostEqual(state.cov[1][1], variance, places=12)
                if t == 1:
                    self.assertEqual(state.mean[0], state.mean[1])

    def test_exit_is_undiscounted_and_ties_exit(self):
        self.assertEqual(score(0.6, 0, 0.9, 1, 0.58).wrong, 1)
        self.assertEqual(score(1, 0, 0.5, 1, 0.5).wrong, 0)
        self.assertEqual(score(0.5, 0, 1, 1, 0.5).wrong, 1)
        self.assertEqual(score(0, 1, 0.95, -1, 0).wrong, 0.5)
        self.assertAlmostEqual(score(0, 1, 0.99, 1, 0).regret, 0.495)

    def test_perfect_switch_still_lags(self):
        t = 401
        for extra in (1, 103, 270, t):
            path = [1] * t + [-1] * extra
            self.assertEqual(F(sum(path), len(path)), F(t - extra, t + extra))
            self.assertGreaterEqual(sum(path), 0)
            self.assertEqual(F(sum(path[t:]), extra), -1)

    def test_abort_instead_of_silent_clipping(self):
        with self.assertRaises(Failure):
            Gaussian().step((0, 0, 0, 1), 10001, 1, 0)


if __name__ == "__main__":
    unittest.main()
