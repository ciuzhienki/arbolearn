"""Analytic examples, labeled histories, and checks against scalar simulation."""

import unittest
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from random import Random

from development import Run, relative, seed
from moments import Moments, example, reduced, second
from particles import Draw, choose, sample
from review import comparison
from simulator import below, simulator


def exhaustive():
    """Two named slots, three steps, two draws of parents, and no pair recursion."""
    outcomes = {((1, 0, Q(1, 2)),): Q(1)}
    for t in range(3):
        nxt = defaultdict(int)
        for state, value in outcomes.items():
            weights = [mass * (1 + 3 * y) for _, y, mass in state]
            children = []
            for (old, _, mass), weight in zip(state, weights, strict=True):
                probability = weight / sum(weights)
                child_mass = Q(1, 2) if not t else mass / (2 * probability)
                for survival in range(2):
                    alive = old * survival
                    for flag in range(2):
                        p = probability * (3 if flag == alive else 1) / 8
                        children.append(((alive, flag, child_mass), p))
            for (a, x), (b, y) in product(children, repeat=2):
                nxt[a, b] += value * x * y
        outcomes = nxt
    risk = total = variance = spread = covariance = 0
    for slots, p in outcomes.items():
        r = sum(alive * m for alive, _, m in slots)
        s = sum(m for _, _, m in slots)
        risk += p * r
        total += p * s
        variance += p * (r - Q(1, 8)) ** 2
        spread += p * (s - 1) ** 2
        covariance += p * (s - 1) * (r - Q(1, 8))
    return risk, total, Moments(variance, spread, covariance)


class ProposalTests(unittest.TestCase):
    def test_conditional_positive_and_negative(self):
        high, low = Q(1, 16), Q(1, 256)
        for a, b, error, accept in (
            (high, low, 6111, 59049),
            (low, high, 20511, 63504),
        ):
            score, mse, ratio, direct, pick = example(a, b, 4)
            self.assertEqual(score, Q(17, 512))
            self.assertEqual(mse, Q(error, 524288))
            self.assertEqual(direct, Q(8190, 524288))
            self.assertEqual(pick, Q(accept, 65536))
            self.assertEqual(ratio, (88 * a + 37 * b) / 125)

    def test_two_selections_keep_joint_moments(self):
        risk, total, expected = exhaustive()
        self.assertEqual((risk, total), (Q(1, 8), 1))
        self.assertNotEqual(expected.covariance, 0)
        self.assertEqual(second(2, Q(1, 2), Q(3, 4), 4, (1, 2), 3), expected)

    def test_direct_and_inverse_calls(self):
        s = Q(3, 4)
        good = Q(2, 3)
        base = second(3, s, good, 1, (), 4)
        self.assertEqual(base, Moments(s**4 * (1 - s**4) / 3, 0, 0))
        flat = second(3, s, good, 1, (1, 3), 4)
        self.assertEqual(flat.mass_variance, 0)
        self.assertGreater(flat.variance, base.variance)
        self.assertEqual(
            second(3, s, good, Q(1, 4), (1, 3), 4), second(3, s, 1 - good, 4, (1, 3), 4)
        )
        with self.assertRaises(ValueError):
            second(3, s, good, 0, (1, 3), 4)

    def test_disjoint_streams_and_empty_score(self):
        case = Run(4, 245, 195, 11, "Guided")
        other = case._replace(method="Shrink")
        self.assertEqual(
            seed("develop", case, "world"), seed("correct", other, "world")
        )
        self.assertNotEqual(seed("develop", case, "world"), seed("tune", case, "world"))
        self.assertNotEqual(
            seed("develop", case, "Guided"), seed("correct", other, "Shrink")
        )
        values = {(4, 245): Q(1, 16), (4, 190): Q(1, 12)}
        baseline = {(4, 245): Q(0), (4, 190): Q(1, 6)}
        self.assertEqual(relative(values, baseline, 3), Q(7, 4))

    def test_reduced_equals_pairs(self):
        for n, a, g, times in product(
            (1, 2, 7), (Q(0), Q(1, 2), Q(2, 3), Q(1)), (1, 4), ((), (1,), (1, 4))
        ):
            args = (n, Q(5, 8), a, g, times, 6)
            expected = second(*args)
            self.assertEqual(reduced(*args), (expected.variance, expected.covariance))

    def test_one_selection_difference(self):
        n, s, g, a = 5, Q(2, 3), 4, Q(7, 8)
        p, q = s**2, s**3
        c1 = (a * g + 1 - a) * (a / g + 1 - a)
        c0 = (a + (1 - a) * g) * (a / g + 1 - a)
        diff = Q(n - 1, n**2) * p * q * (p * (c1 - 1) + (1 - p) * (c0 - 1 + q))
        direct = p * q * (1 - p * q) / n
        self.assertEqual(second(n, s, a, g, (2,), 5).variance - direct, diff)

    def test_certificates(self):
        s = Q(5, 6)
        n = 40
        p = s**32
        base = p * (1 - p) / n
        for gates in ((24,), (16, 24), (8, 16, 24)):
            flat = second(n, s, Q(1, 2), 1, gates, 32).variance
            self.assertGreater(flat, base)
            for a in (Q(0), Q(1, 2), Q(2, 3)):
                self.assertGreater(second(n, s, a, 4, gates, 32).variance, flat)
            self.assertLess(
                second(n, s, Q(15, 16), 4, gates, 32).variance, Q(17, 20) * base
            )

        def bound(q, tau):
            return Q(361, 1024) + q + (Q(798, 1024) - q) * tau

        self.assertEqual(bound(Q(1, 2), Q(33, 64)), Q(32655, 32768))
        self.assertLess(Q(29, 32) ** 8, Q(91, 200))
        self.assertEqual(bound(Q(91, 200), Q(41, 320)), Q(3477871, 4096000))

    def test_roles(self):
        self.assertEqual(comparison("primary", "Direct", 240), "primary")
        self.assertEqual(comparison("primary", "Direct", 128), "secondary")
        self.assertEqual(comparison("primary", "Flat", 240), "secondary")
        self.assertEqual(comparison("primary", "Shrink", 240), "exploratory")
        self.assertEqual(comparison("tuned", "Direct", 240), "tuned")

    def test_single_particle(self):
        p = Q(2, 3) ** 6
        for gain in (1, 4, 10**20):
            self.assertEqual(
                second(1, Q(2, 3), Q(1, 4), gain, (1, 3, 4), 6),
                Moments(p * (1 - p), 0, 0),
            )
        for name in ("Flat", "Late", "Guided", "Shrink"):
            flags = iter([0, 1, 0, 1])

            def advance(parents, masks=flags):
                if parents is not None:
                    self.assertEqual(parents, [0])
                return next(masks)

            row = sample(1, name, advance, Random(11).getrandbits)
            self.assertEqual(row.total_mass, row.denominator)
            self.assertEqual(row.failed_mass, row.denominator)

    def test_support_and_integer_boundaries(self):
        mass = [10**30, 1]
        picks = iter((10**30 - 1, 10**30))
        parents, out, scale = choose(2, mass, sum(mass), 4, lambda _: next(picks))
        self.assertEqual(parents, [0, 1])
        for j in range(2):
            probability = Q(mass[j] * (1 + 3 * j), 10**30 + 4)
            self.assertEqual(2 * probability * out[j] / scale, Q(mass[j], sum(mass)))
        with self.assertRaises(ValueError):
            choose(0, [1, 0], 1, 4, lambda _: 0)
        with self.assertRaises(ValueError):
            choose(0, [1], 1, -2, lambda _: 0)

    def test_quotas_preserve_mass(self):
        for flag, quota in product(range(16), (-1, -2, -3)):
            mass = [2, 9, 5, 1]
            indices, out, d = choose(
                flag, mass, sum(mass), quota, lambda bound: bound - 1
            )
            self.assertEqual(len(out), 4)
            self.assertEqual(sum(out), d)
            selected = sum(
                v for i, v in zip(indices, out, strict=True) if flag >> i & 1
            )
            truth = sum(v for i, v in enumerate(mass) if flag >> i & 1)
            self.assertEqual(Q(selected, d), Q(truth, sum(mass)))

    def test_discarded_draws_are_charged(self):
        bits = iter([3, 3, 2, 0])
        draw = Draw(lambda _: next(bits))
        self.assertEqual(draw(3), 2)
        self.assertEqual((draw.trials, draw.bits), (3, 6))
        self.assertEqual(draw(1), 0)
        with self.assertRaises(ValueError):
            draw(0)
        self.assertEqual((draw.trials, draw.bits), (4, 6))

    def test_bit_comparison(self):
        planes = [sum((j >> i & 1) << j for j in range(256)) for i in range(8)]
        for k in range(256):
            self.assertEqual(below(planes, k) & (2**256 - 1), 2**k - 1)

    def test_scalar_replay_of_shared_ancestors(self):
        width = 7
        simulator_step = simulator(width, 251, 189, 31)
        rng = Random(31)

        def numbers():
            columns = [rng.getrandbits(width) for _ in range(8)]
            return [
                sum((c >> j & 1) << i for i, c in enumerate(columns))
                for j in range(width)
            ]

        alive = [True] * width
        for t in range(4):
            parents = None if not t else [0, 0, 1, 1, 1, 2, 2]
            if parents:
                alive = [alive[i] for i in parents]
            for _ in range(8):
                alive = [a and x < 251 for a, x in zip(alive, numbers(), strict=True)]
            report = (
                alive
                if t == 3
                else [a == (x < 189) for a, x in zip(alive, numbers(), strict=True)]
            )
            self.assertEqual(
                simulator_step(parents), sum(v << i for i, v in enumerate(report))
            )
        with self.assertRaises(ValueError):
            simulator_step(None)


if __name__ == "__main__":
    unittest.main()
