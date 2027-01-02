"""Independent small-history enumeration and checks of the loss definitions."""

import itertools
import math
import unittest
from fractions import Fraction as F

import bounded as b


def ordered_fit(method, samples):
    """Use all six individual labels. Compute sigmoid through the hyperbolic tangent."""
    a, c = 0.0, 0.0
    for step in range(1, 33):
        derivatives = []
        for y, x in zip(samples, (-1, -1, 0, 0, 1, 1), strict=True):
            z = a + c * x
            q = 0.5 + z / 4
            p = (1 + math.tanh(z / 2)) / 2
            g = {
                "Log": p - y,
                "Link": (1 - math.tanh(z / 2) ** 2) * (p - y),
                "Square": q - y,
                "Huber": min(1, max(-1, 3 * (q - y))) / 3,
            }[method]
            derivatives.append((g, x * g))
        a -= sum(g for g, _ in derivatives) / 3
        c -= sum(g for _, g in derivatives) / 3
        if step in (4, 32):
            yield (a - c / 2, a + c / 2)


class Check(unittest.TestCase):
    def test_ordered_draws(self):
        # At b=1 the risky success probabilities at -1, 0, 1 are 1/2, 4/5 and 16/17.
        p = (F(1, 2),) * 2 + (F(4, 5),) * 2 + (F(16, 17),) * 2
        targets = (F(2, 3), F(8, 9))
        computed = b.evaluate({2: b.histories(2)}, (F(1),), (1, 3))
        for method in b.LOSSES:
            safe = tuple(ordered_fit(method, [0.75] * 6))
            total = [F(0), F(0)]
            for bits in itertools.product((0, 1), repeat=6):
                probability = math.prod(
                    v if k else 1 - v for k, v in zip(bits, p, strict=True)
                )
                for i, q in enumerate(ordered_fit(method, bits)):
                    take_left = q[0] > safe[i][0] + 1e-12
                    take_right = q[1] > safe[i][1] + 1e-12
                    value = (targets[0] if take_left else b.SAFE) + (
                        targets[1] if take_right else b.SAFE
                    )
                    total[i] += probability * (b.SAFE + targets[1] - value) / 2
            answer = computed[2, "odds", (method, 2)][0]
            for exact, v in zip(total, answer[1:3], strict=True):
                self.assertAlmostEqual(float(exact), v, places=14)

    def test_scales(self):
        for name in b.LOSSES:
            self.assertAlmostEqual(b.gradient(name, 0, 0.75, False), -0.25)
        self.assertAlmostEqual(
            b.gradient("Huber", 4 * (F(26, 27) - 0.5), 0.9, True), 0.0
        )
        self.assertLess(
            b.gradient("Huber", 4 * (float(F(14, 15)) - 0.5), 0.9, True), 0.0
        )
        self.assertGreater(
            b.gradient("Square", 4 * (float(F(14, 15)) - 0.5), 0.9, True), 0.0
        )

    def test_control(self):
        checks = b.single()
        self.assertEqual(checks[1][2], F(9, 10) ** 8)
        self.assertEqual(checks[1][2:4], checks[2][2:4])
        self.assertEqual(checks[5][2:4], checks[6][2:4])

    def test_endpoints_and_margins(self):
        for odds, take in zip(
            b.TEST, ((False, False), (False, True), (True, True)), strict=True
        ):
            aff, sig = (b.law(odds, f) for f in b.FAMILIES)
            self.assertEqual(aff[::4], sig[::4])
            for p in aff, sig:
                self.assertEqual(tuple(v > b.SAFE for v in p[1::2]), take)

    def test_gate(self):
        benchmark = (0.001, 0.0, 0.002, 0.01, 0.1, 0.02)
        rows = {m: benchmark for m in (*b.LOSSES, "Pool")}
        rows["Log"] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.assertTrue(b.gate(rows, "Pool")[-1])
        rows["Log"] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.02001)
        self.assertFalse(b.gate(rows, "Pool")[-1])


if __name__ == "__main__":
    unittest.main()
