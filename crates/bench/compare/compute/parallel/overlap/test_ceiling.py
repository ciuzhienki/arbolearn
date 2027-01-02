"""Structural controls and analytic ceilings, without a research stream."""

import unittest
from bisect import bisect_right
from fractions import Fraction as F
from itertools import permutations, product

from boxes import median
from decision import active_bounds
from geometry import DEN, SETTINGS, VALUE, D, Q, limits, truth
from mirror import losses, moments, power
from oracle import assigned, boundaries, masses, response


def fast_pair(bins, tilt, beta, alpha):
    if any(x in (alpha, beta) for x in bins):
        return (F(1, 2), F(1, 2), F(-1, 2), F(-1, 2))
    classes = [[], [], []]
    for i, k in enumerate(bins):
        classes[int(k > beta) + int(k > alpha)].append(i)
    low, mid, high = classes
    out = [None] * 4

    def pair(ids):
        i, j = ids
        a, b = (tilt * (2 * bins[k] + 1 - Q) for k in ids)
        u, v = (4 * Q + a) * (4 * Q - b), (4 * Q - a) * (4 * Q + b)
        out[i] = F(u - v, 2 * (u + v))
        out[j] = -out[i]

    for ids, sign in ((low, -1), (high, 1)):
        if len(ids) == 2:
            pair(ids)
        else:
            [i] = ids
            out[i] = F(sign, 2)
    if len(mid) == 2:
        pair(mid)
    elif mid:
        [i] = mid
        out[i] = F(1 if len(low) == 1 else -1, 2)
    return tuple(out)


class TestCeiling(unittest.TestCase):
    def test_slot_factorization(self):
        for tilt in (2, 3):
            beta, alpha = (
                bisect_right(boundaries(k, False), D // 2) - 1 for k in (-tilt, tilt)
            )
            self.assertLess(beta, alpha)
            for label in (-tilt, tilt):
                scores = boundaries(label, False)
                self.assertNotIn(D // 2, scores)
                self.assertEqual(median(label), bisect_right(scores, D // 2) - 1)
            for nlow, nhigh in product((1, 2), repeat=2):
                nmid = 4 - nlow - nhigh
                for low, mid, high in (
                    ((0, beta - 1), (beta + 1, alpha - 1), (alpha + 1, Q - 1)),
                    ((1, 1), (Q // 2, Q // 2), (Q - 1, Q - 1)),
                ):
                    points = low[:nlow] + mid[:nmid] + high[:nhigh]
                    for bins in permutations(points):
                        exact = assigned([masses(x, tilt, True) for x in bins])
                        self.assertEqual(fast_pair(bins, tilt, beta, alpha), exact)
            # Tagged records in original slot order for the direct fallback.
            split = (alpha, Q - 1, beta, Q - 1)
            self.assertEqual(
                fast_pair(split, tilt, beta, alpha),
                (F(1, 2), F(1, 2), F(-1, 2), F(-1, 2)),
            )
            base = 2 * (8 * Q + 8 * Q)
            self.assertEqual(F(base, D), F(8, Q))
            self.assertLess(F(8, Q) * limits()[0][0], F(27, 10**6))

    def test_expected_regret_certificates(self):
        groups = active_bounds()
        for group, penalty in (
            (
                ("I", "G"),
                F(
                    30525018517954966248201170005358557856874739814263399,
                    5746858278247083218843801351813659438570271708188508160,
                ),
            ),
            (
                ("S", "SG"),
                F(
                    1672366062680477605064693785021096851355451840080181,
                    239452428260295134118491722992235809940427987841187840,
                ),
            ),
        ):
            for tag in group:
                cert = groups[tag + ".All"]
                self.assertEqual(F(cert["regret_lower"]), penalty)
                self.assertEqual(
                    F(cert["gain_upper"]) + penalty, F(power()["mean_loss"])
                )
                self.assertLess(F(cert["gain_upper"]), F(1, 200))

    def test_analytic_regret_and_tail(self):
        cert = power()
        self.assertEqual(
            F(cert["mean_loss"]),
            F(911150299755601098214896789457, 121694457621910022543683507716096),
        )
        self.assertLess(F(cert["mean_loss"]), F(cert["zero_variance_threshold"]))
        self.assertTrue(
            F(3498, 10000) < F(cert["small_loss_probability"]) < F(3499, 10000)
        )
        a, b = map(F, cert["exponents"])
        self.assertGreater(a, 20)
        self.assertGreater(b, 11)
        for scene in SETTINGS:
            self.assertEqual(sum(losses(scene).values()), 1)
        # Reversing the action does not reverse the strict tie convention.
        self.assertNotEqual(moments(SETTINGS[0]), moments(SETTINGS[4]))

    def test_population_matches_independent_oracle(self):
        for b, edge in product((-1, 1), (False, True)):
            values = [response(j, b, edge, 0) for j in range(Q)]
            for tilt in (2, 3):
                table = truth(b, tilt, edge)
                for a, expected, gate in (
                    (tilt, table.a, table.ga),
                    (-tilt, table.b, table.gb),
                ):
                    masses = boundaries(a, False)
                    total = hits = 0
                    for j, (v, impulse) in enumerate(values):
                        weight = masses[j + 1] - masses[j]
                        total += weight * v
                        hits += weight * (impulse == -35 * (VALUE // 32))
                    self.assertEqual((total, hits * VALUE), (expected, gate))
                    self.assertEqual(masses[-1] * VALUE, DEN)


if __name__ == "__main__":
    unittest.main()
