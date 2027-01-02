"""Fraction reference for a signed posterior increment from discovery order."""

import unittest
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations


def histories(prior, low, high, k, order):
    """Return masses by pilot length and last discovery's stop bit, or None for no discovery."""
    d = len(order)
    if k < 2 or not 0 < low < high or not prior or min(prior) <= 0:
        raise ValueError("invalid menu")
    if not d or len(set(order)) != d or not 0 <= min(order) <= max(order) < len(prior):
        raise ValueError("invalid order")

    def one_list(start):
        old = sum(prior[i] for i in order[:start])
        arrival = F(1)
        for h in range(start, d + 1):
            # Integrate only continuing repeats. A wrong new label loses its mass.
            ticket = arrival / (high * sum(prior) - (high - low) * old)
            if old:
                yield h, None if h == start else False, ticket * low * old
            if h == d:
                return
            new = prior[order[h]]
            yield h + 1, True, ticket * low * new
            arrival = ticket * (high - low) * new
            old += new

    pilots = {0: F(1)}
    for _ in range(k - 1):
        end = defaultdict(F)
        for start, mass in pilots.items():
            for size, _, chance in one_list(start):
                end[size] += mass * chance
        pilots = end
    return {
        (h, stop): mass * chance
        for h, mass in pilots.items()
        for size, stop, chance in one_list(h)
        if size == d
    }


def edges(p, s, x, order, h, stop):
    """Expand a fixed last list into unordered edge weights without averaging any stop bit."""
    weights = defaultdict(F)
    carry = F(1)
    v = 1 - s
    for size in range(h, len(order) + 1):
        known = order[:size]
        left = 1 - sum(p[j] for j in known)
        total = left + sum(p[j] * x[j] for j in known)
        g = left + s * (1 - left)
        for i, j in combinations(known, 2):
            weights[min(i, j), max(i, j)] += carry * p[i] * p[j] / total
        if size == len(order):
            break
        i = order[size]
        carry *= g / total
        for j in known:
            weights[min(i, j), max(i, j)] += carry * p[j]
        if size + 1 < len(order):
            j = order[size + 1]
            weights[min(i, j), max(i, j)] += carry * (g - v * p[i]) / (2 * v)
        elif stop:
            break
        carry *= (1 - x[i]) / v
    return weights


def normalize(prior, low, high, order, paid):
    p = tuple(F(count, sum(prior)) for count in prior)
    s = F(low, high)
    x = {i: F(paid[i], high) for i in order}
    if not all(s <= value <= 1 for value in x.values()):
        raise ValueError("invalid multiplier")
    return p, s, x


def sequence(prior, low, high, k, order, paid):
    """Return (order mass, dense posterior minus prior estimate) in menu order."""
    paths = histories(prior, low, high, k, order)
    p, s, x = normalize(prior, low, high, order, paid)
    mass = sum(paths.values())
    result = [F(0)] * len(p)
    for (h, stop), chance in paths.items():
        for (i, j), weight in edges(p, s, x, order, h, stop).items():
            flow = chance * weight * (x[i] - x[j])
            result[i] += flow
            result[j] -= flow
    return mass, tuple(y / mass for y in result)


def narrow(s, a, b):
    """Upper bound on the absolute edge flow if the full menu is in [a,b] with a > s."""
    v = 1 - s
    return (b - a) * (F(1, 2) + v * max(0, 1 - 2 * v) / 4) / (a - s)


class FlowTests(unittest.TestCase):
    def check_menu(self, prior, low, high, k, multipliers):
        n = len(prior)
        labels = range(n)
        args = prior, low, high, k
        p, s, x = normalize(prior, low, high, labels, multipliers)
        z = sum(p[i] * x[i] for i in labels)
        a, b = min(x.values()), max(x.values())
        bound = 1 + s
        if a > s:
            bound = min(bound, narrow(s, a, b))
        pilot_mass = defaultdict(F)
        contributions = defaultdict(lambda: defaultdict(F))
        mean = [F(0)] * n
        for d in range(1, n + 1):
            for order in permutations(labels, d):
                paid = {i: multipliers[i] for i in order}
                mass, result = sequence(*args, order, paid)
                self.assertEqual(sum(result), 0)
                self.assertGreaterEqual(sum(x[i] * result[i] for i in labels), 0)
                for i in labels:
                    if i not in paid:
                        self.assertEqual(result[i], 0)
                    mean[i] += mass * result[i]
                paths = histories(*args, order)
                for (h, stop), chance in paths.items():
                    pilot = order[:h]
                    pilot_mass[pilot] += chance
                    if stop is True:
                        repeat = paths[h, False]
                        expected = (1 - s) * sum(p[i] for i in order)
                        self.assertEqual(repeat / (chance + repeat), expected)
                    total = F(0)
                    for (i, j), weight in edges(p, s, x, order, h, stop).items():
                        self.assertGreaterEqual(weight, 0)
                        total += weight * abs(x[i] - x[j])
                        contributions[pilot][i, j] += chance * weight
                    self.assertLessEqual(total, bound)
        self.assertEqual(sum(pilot_mass.values()), 1)
        self.assertEqual(mean, [w * (x[i] / z - 1) for i, w in enumerate(p)])
        for pilot, mass in pilot_mass.items():
            for i, j in combinations(labels, 2):
                self.assertEqual(contributions[pilot][i, j], mass * p[i] * p[j] / z)

    def test_conditional_means(self):
        self.check_menu((2, 1, 3, 4), 1, 5, 4, (1, 3, 5, 2))
        self.check_menu((3, 1, 2), 7, 10, 4, (8, 10, 9))
        self.check_menu((1, 2, 3), 1, 10, 4, (8, 9, 8))
        self.check_menu((2, 2, 1), 2, 4, 4, (3, 3, 3))
        self.check_menu((1,), 1, 4, 4, (2,))
        top = 2**64 - 1
        self.check_menu((2, top - 3, 1), 1, top, 4, (top - 1, 2, top))

    def test_reverse_scan(self):
        # For two actions, the first and last raw tickets plus the paid set fix both orders.
        args = (1, 2), 1, 3, 4
        paid = {0: 1, 1: 3}
        p = (F(1, 3), F(2, 3))
        truth = F(6, 7) - p[1]
        both = flipped = F(0)
        for i, u in enumerate(p):
            single = (u / (3 - 2 * u)) ** 4
            _, alone = sequence(*args, (i,), {i: paid[i]})
            self.assertEqual(alone[1], 0)
            mass, forward = sequence(*args, (i, 1 - i), paid)
            self.assertEqual(mass, u - single)
            for j, w in enumerate(p):
                chance = u * w - (single if i == j else 0)
                _, reverse = sequence(*args, (j, 1 - j), paid)
                both += chance * (forward[1] + reverse[1]) / 2
            flipped += mass * sequence(*args, (1 - i, i), paid)[1][1]
        self.assertEqual(both, truth)
        self.assertNotEqual(flipped, truth)

    def test_negative_coordinate(self):
        mass, result = sequence((1, 10), 1, 2, 4, (1, 0), {0: 1, 1: 2})
        self.assertEqual(mass, F(6085, 14256))
        self.assertEqual(F(1, 11) + result[0], -F(11, 8519))

    def test_narrow_bound(self):
        low, high = 6171993, 45605201
        s = F(low, high)
        a, b = F(16445005, high), F(17116138, high)
        risk = 2 * narrow(s, a, b) * (b - a) / (4 * a)
        self.assertLess(risk, F(667, 1000000))


if __name__ == "__main__":
    unittest.main()
