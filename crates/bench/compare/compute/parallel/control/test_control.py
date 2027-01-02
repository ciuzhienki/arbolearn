"""Small finite examples. All probabilities and payoffs use rational arithmetic."""

import unittest
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm, prod
from statistics import mean, pvariance

from control import adjusted, contrast, difference, kernel, projections

HALF = Q(1, 2)


def trajectories(retention, accuracy, shared=False):
    for bits in product(range(2), repeat=4):
        hidden = tuple(prod(bits[: i + 1]) for i in range(4))
        chance = prod(
            s if survives else 1 - s
            for s, survives in zip(retention, bits, strict=True)
        )
        for flags in product(range(2), repeat=1 if shared else 3):
            probability = chance * prod(accuracy if x else 1 - accuracy for x in flags)
            if probability:
                observed = tuple(
                    int(hidden[i] == flags[i % len(flags)]) for i in range(3)
                )
                yield hidden, observed, probability


def deadline(retention, accuracy, shared=False):
    result = defaultdict(int)
    for hidden, observed, chance in trajectories(retention, accuracy, shared):
        result[(*observed, hidden[-1])] += chance
    return dict(result)


def information(states, j):
    """Group by active prefix and alert. Resolved prefixes contribute zero."""
    failure = [Q(0), Q(0)]
    mass = [Q(0), Q(0)]
    for hidden, observed, chance in states:
        if j == 1 or hidden[j - 2]:
            alert = observed[j - 1]
            mass[alert] += chance
            failure[alert] += chance * hidden[-1]
    base = sum(failure) / sum(mass)
    return sum(m * (p / m - base) ** 2 for p, m in zip(failure, mass, strict=True))


def gated(u, a, last=None):
    """Exhaust the two-alert rule with one independent conditional sibling."""
    law = defaultdict(int)
    gate = Q(0)
    blocks = [u] * 3 + [u if last is None else last]
    for hidden, (first, second, main), chance in trajectories(blocks, a):
        failure = hidden[-1]
        if not (first and second):
            law[8 * failure] += chance
            continue
        gate += chance
        for keep, correct in product(range(2), repeat=2):
            side = int((hidden[1] * keep) == correct)
            value = adjusted(failure, [(Q(1, 8), main, [side])])
            probability = (u if keep else 1 - u) * (a if correct else 1 - a)
            law[8 * value] += chance * probability
    return gate, law


def acceptance(law, n):
    """For integer scores 8F−D, sum coefficients below 9n/8 after shifting by one."""
    denominator = lcm(*(x.denominator for x in law.values()))
    weights = [(int(score + 1), int(p * denominator)) for score, p in law.items()]
    mass = [1] + [0] * ((9 * n - 1) // 8)
    for i in range(n):
        updated = [0] * len(mass)
        for shift, weight in weights:
            for j in range(min(10 * i + 1, len(mass) - shift)):
                updated[j + shift] += weight * mass[j]
        mass = updated
    return Q(sum(mass), denominator**n)


def first_path(n, p, cases):
    """Condition on the first path, then use the exact binomial law for the rest."""
    cost = score = accept = Q(0)
    for (alert, fail), probability in cases.items():
        m = n - 1 + alert * (n // 4)
        cost += probability * (m + 1) * 32
        score += probability * (fail + (n - 1) * p) / n
        for failures in range(m + 1):
            if 64 * (fail * m + (n - 1) * failures) >= n * m:
                break
            accept += (
                probability
                * comb(m, failures)
                * p**failures
                * (1 - p) ** (m - failures)
            )
    return cost, score, accept


class Controls(unittest.TestCase):
    def test_fixed_coefficient_and_decision(self):
        raw, corrected, flipped, wrong = [], [], [], []
        for x, z, u in product(range(4), repeat=3):
            alert, side = int(x == 0), int(z == 0)
            event = int(alert and u < 3)
            reverse = int(not alert and u == 0)
            raw.append(event)
            corrected.append(adjusted(event, [(Q(1, 4), alert, [side])]))
            flipped.append(adjusted(reverse, [(Q(1, 4), alert, [side])]))
            wrong.append(adjusted(event, [(Q(1, 4), alert, [int(z < 2)])]))
        self.assertEqual(mean(raw), Q(3, 16))
        self.assertEqual(pvariance(raw), Q(39, 256))
        self.assertEqual(
            (mean(corrected), pvariance(corrected)), (Q(3, 16), Q(27, 256))
        )
        self.assertEqual((mean(flipped), pvariance(flipped)), (Q(3, 16), Q(51, 256)))
        self.assertEqual(mean(wrong) - mean(raw), Q(1, 16))
        self.assertEqual(mean(max(Q(0), x) for x in corrected) - mean(raw), Q(3, 256))
        pair = (min(corrected), Q(1, 4))
        self.assertIn(pair[1], corrected)
        self.assertEqual(mean(pair), 0)
        self.assertEqual(mean(max(Q(0), x) for x in pair), Q(1, 8))
        accepted = lambda x: int(5 * x < 1)
        self.assertEqual(sum(map(accepted, raw)), 52)
        self.assertEqual(sum(map(accepted, corrected)), 40)

    def test_full_extra_work_only_ties(self):
        raw = []
        corrected = []
        for x, y, s, t in product(range(2), repeat=4):
            blocks = [(Q(1, 4), x, [s]), (HALF, x * y, [x * t])]
            raw.append(x * y)
            corrected.append(adjusted(x * y, blocks))
        self.assertEqual(mean(raw), mean(corrected))
        self.assertEqual(pvariance(raw), Q(3, 16))
        self.assertEqual(pvariance(corrected), Q(3, 32))
        with self.assertRaises(ValueError):
            difference(0, [])

    def test_dependent_held_out_folds(self):
        d = [difference(x, [s]) for x, s in product(range(2), repeat=2)]
        pooled = [(-x * y - y * x) / 2 for x, y in product(d, repeat=2)]
        self.assertEqual(mean(pooled), 0)
        self.assertEqual(pvariance(pooled), Q(1, 4))
        self.assertEqual(mean(-x * x for x in d), -HALF)

    def test_off_diagonal_and_covariance(self):
        for u, a in product((HALF, Q(2, 3)), (Q(0), HALF, Q(3, 4), Q(1))):
            law = deadline([u] * 4, a)
            avg, v1, v2 = projections(law)
            self.assertEqual(avg, 0)
            covariance = square = Q(0)
            for (x, p), (y, q) in product(law.items(), repeat=2):
                c = contrast([x, y])
                square += p * q * c * c
                covariance += p * q * c * (Q(x[-1] + y[-1], 2) - u**4)
            self.assertEqual(covariance, -((2 * a - 1) ** 2) * u**5 * (1 - u) ** 2)
            self.assertEqual(square, 2 * v1 + v2)
        rows = [(1, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 1), (1, 0, 0, 1)]
        self.assertEqual(
            contrast(rows),
            Q(
                sum(
                    kernel(x, y)
                    for i, x in enumerate(rows)
                    for j, y in enumerate(rows)
                    if i != j
                ),
                12,
            ),
        )
        with self.assertRaises(ValueError):
            contrast(rows[:1])

    def test_limits_and_misspecification(self):
        location, v1, v2 = projections(deadline([HALF] * 4, Q(1)))
        self.assertEqual((location, v1, v2), (0, Q(5, 1024), Q(27, 512)))
        fraction = Q(1, 64) ** 2 / Q(15, 256)
        self.assertEqual(fraction / (4 * v1 + 2 * v2), Q(1, 30))
        self.assertEqual(fraction / (4 * v1 + 2 * v2 / 15), Q(8, 51))
        self.assertEqual(fraction / (4 * v1), Q(16, 75))
        self.assertEqual(
            projections(deadline([HALF] * 3 + [Q(1, 4)], Q(1)))[0], Q(1, 64)
        )
        self.assertEqual(projections(deadline([HALF] * 4, Q(3, 4), True))[0], Q(3, 32))

    def test_deadline_opportunities(self):
        a = Q(15, 16)
        rho = 2 * a - 1
        for s, expected in (
            (220, [136, 459, 1542, 1353, 1362]),
            (224, [202, 587, 1708, 2610, 2632]),
            (228, [291, 735, 1857, 4763, 4820]),
            (232, [410, 901, 1980, 8095, 8244]),
        ):
            u = Q(s, 256) ** 8
            p = u**4
            variance = p * (1 - p)
            w = a * u + (1 - a) * (1 - u)
            r = []
            for j in (1, 2, 3):
                info = information(trajectories([u] * 4, a), j)
                r.append(info / variance)
                target = rho**2 * u ** (5 - j) * (1 - u) ** 2 / (w * (1 - w) * (1 - p))
                self.assertEqual(r[-1], target)
            self.assertLess(sum(r), Q(1, 3))
            self.assertLess(max(r) / (2 - max(r)), Q(11, 100))
            mu, v1, v2 = projections(deadline([u] * 4, a))
            self.assertEqual(mu, 0)
            k = 2 * p * rho**2 * u * (1 - u) ** 2
            values = [round(v * 10_000) for v in r]
            for n in (32, 128):
                saved = k**2 / (variance * (4 * v1 + 2 * v2 / (n - 1)))
                self.assertLess(saved / (1 - saved), Q(84, 10_000))
                values.append(round(saved * 1_000_000))
            self.assertEqual(values, expected)

    def test_two_alert_gate(self):
        direct = {32: [Q(0), Q(0)], 128: [Q(0), Q(0)]}
        ratios = []
        for a, expected in (
            (Q(15, 16), [-53748, 9025, 66214, 5618]),
            (HALF, [-57546, 8892, 54605, 5837]),
            (Q(1, 16), [-57817, 9077, 56876, 5793]),
        ):
            policy = {32: [Q(0), Q(0)], 128: [Q(0), Q(0)]}
            for s in (220, 224, 228, 232):
                u = Q(s, 256) ** 8
                p = u**4
                v = p * (1 - p)
                gate, law = gated(u, a)
                self.assertEqual(set(law), {-1, 0, 1, 7, 8, 9})
                self.assertEqual(sum(law.values()), 1)
                self.assertEqual(sum(k * m for k, m in law.items()), 8 * p)
                variance = sum(m * (Q(k, 8) - p) ** 2 for k, m in law.items())
                active = u**2 * a**2
                self.assertEqual(
                    gate, active + u * (1 - u) * a * (1 - a) + (1 - u) * (1 - a) ** 2
                )
                w = u * a + (1 - u) * (1 - a)
                c = p * a**2 * (2 * a - 1) * (1 - u)
                t = active * w * (1 - w) + (gate - active) * a * (1 - a)
                self.assertEqual(variance, v - c / 4 + t / 32)
                work = (1 + gate / 4) * variance / v
                if a > HALF:
                    ratios.append(round(work * 10_000))
                    for n, row in direct.items():
                        ordinary = (1 - p) ** n
                        if n == 128:
                            ordinary += n * p * (1 - p) ** (n - 1)
                        self.assertEqual(ordinary, acceptance({0: 1 - p, 8: p}, n))
                        row[0] += ordinary * (1 - 64 * p) / 4
                        row[1] += ordinary * p / 4
                else:
                    self.assertGreater(work, 1)
                for n, row in policy.items():
                    accept = acceptance(law, n)
                    row[0] += accept * (1 - 64 * p) / 4
                    row[1] += accept * p / 4
            cells = [round(x * 1_000_000) for row in policy.values() for x in row]
            self.assertEqual(cells, expected)
        self.assertEqual(ratios, [9575, 9564, 9613, 9717])
        ordinary = [round(x * 1_000_000) for row in direct.values() for x in row]
        self.assertEqual(ordinary, [-57611, 9155, 68383, 4402])

    def test_step_budgets(self):
        a = Q(15, 16)
        results = defaultdict(list)
        costs = defaultdict(list)
        for s in (220, 224, 228, 232):
            u = Q(s, 256) ** 8
            p = u**4
            gate, law = gated(u, a)
            cases = defaultdict(int)
            for (x, y, _, fail), mass in deadline([u] * 4, a).items():
                cases[x * y, fail] += mass
            self.assertEqual(cases[1, 1], p * a**2)
            self.assertLess(cases[0, 1] / (1 - gate), p)
            self.assertGreater(1 - (1 - gate) ** 32, Q(955, 1000))
            self.assertGreater(1 - (1 - gate) ** 128, Q(999996, 1000000))
            for n in (32, 128):
                cost, score, accept = first_path(n, p, cases)
                self.assertEqual(cost, n * (32 + 8 * gate))
                self.assertEqual(score, p)
                costs[n].append(cost / 32)
                capped = (32 * n) // 40
                self.assertTrue(40 * capped <= 32 * n < 40 * (capped + 1))
                results["first", n].append((p, accept))
                results["capped", capped].append((p, acceptance(law, capped)))
            results["fixed", 33].append((p, (1 - p) ** 33))
        self.assertEqual(
            [round(mean(costs[n]) * 100) for n in (32, 128)], [3313, 13252]
        )
        for key, expected in (
            (("first", 32), (-51410, 8922)),
            (("first", 128), (68560, 4567)),
            (("capped", 25), (-98401, 10859)),
            (("capped", 102), (49356, 6090)),
            (("fixed", 33), (-52430, 8931)),
        ):
            rows = results[key]
            value = mean(a * (1 - 64 * p) for p, a in rows)
            risk = mean(a * p for p, a in rows)
            self.assertEqual((round(value * 1000000), round(risk * 1000000)), expected)

    def test_resolution_in_last_block(self):
        u, a = HALF, Q(15, 16)
        g, law = gated(u, a, last=Q(0))
        b = u**2 * a**2
        t = b / 4 + (g - b) * a * (1 - a)
        self.assertEqual(sum(x * p for x, p in law.items()), 0)
        self.assertEqual(sum(Q(x, 8) ** 2 * p for x, p in law.items()), t / 32)
        self.assertGreater(t, 0)


if __name__ == "__main__":
    unittest.main()
