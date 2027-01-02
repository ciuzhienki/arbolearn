"""Exact two-stage pair estimates on small menus, using separate last-list histories."""

import unittest
from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations


def stops(p, s, order, start):
    """Enumerate one list's ending prefix, final discovery stop bit, and probability."""
    v = 1 - s
    b = sum(p[i] for i in order[:start])
    g = 1 - v * b
    if b:
        yield start, None, s * b / g
    live = F(1)
    for r in range(start, len(order)):
        i = order[r]
        live *= p[i] / g
        b += p[i]
        g = 1 - v * b
        yield r + 1, True, live * s
        live *= v
        yield r + 1, False, live * s * b / g


def histories(p, s, k, order):
    """Enumerate pilot lengths, second-stage boundaries and both final stop bits."""
    transitions = [tuple(stops(p, s, order, h)) for h in range(len(order) + 1)]
    pilots = {0: F(1)}
    for _ in range(k - 2):
        out = defaultdict(F)
        for start, weight in pilots.items():
            for end, _, chance in transitions[start]:
                out[end] += weight * chance
        pilots = out
    for start, weight in pilots.items():
        for middle, stopped, first in transitions[start]:
            for end, final, last in transitions[middle]:
                if end == len(order):
                    yield start, middle, stopped, final, weight * first * last


def teacher(p, s, x, order, start, end, stopped):
    """Evaluate one posterior path by substitution from the end."""
    v = 1 - s

    def base(size):
        mass = {i: p[i] * x[i] for i in order[:size]}
        a = sum(mass.values())
        return a, {i: w / a for i, w in mass.items()}

    _, result = base(end)
    for pos in reversed(range(start, end)):
        i = order[pos]
        a, known = base(pos)
        b = sum(p[j] for j in known)
        fraction = (1 - v * b) / (a + 1 - b)
        keep = F(0) if pos == end - 1 and stopped else (1 - x[i]) / v
        new = defaultdict(F)
        for j, weight in known.items():
            new[j] += (1 - fraction) * weight
        new[i] += fraction * (1 - keep)
        for j, weight in result.items():
            new[j] += fraction * keep * weight
        result = new
    return result


def baseline(p, s, order, middle):
    known = order[:middle]
    b = sum(p[i] for i in known)
    if middle == len(order):
        return {i: p[i] / b for i in known}
    result = {i: (1 - s) * p[i] for i in known}
    result[order[middle]] = 1 - (1 - s) * b
    return result


def samples(prior, low, high, k, order, paid):
    if k < 3 or not 0 < low < high or not prior or min(prior) <= 0:
        raise ValueError("invalid menu")
    if (
        not order
        or len(set(order)) != len(order)
        or not 0 <= min(order) <= max(order) < len(prior)
    ):
        raise ValueError("invalid order")
    p = tuple(F(w, sum(prior)) for w in prior)
    x = {i: F(paid[i], high) for i in order}
    s = F(low, high)
    if not all(s <= w <= 1 for w in x.values()):
        raise ValueError("invalid multiplier")
    for start, middle, stopped, _, chance in histories(p, s, k, order):
        r = teacher(p, s, x, order, start, middle, stopped)
        t = baseline(p, s, order, middle)
        yield start, middle, stopped, chance, r, t


def factor(a, b, high, symmetric, split):
    if symmetric:
        return F(a - b, a + b)
    if split:
        left = (high // a).bit_length() - 1
        right = (high // b).bit_length() - 1
        if left != right:
            return F(a - b, a) if left < right else F(0)
    return F(a - b, 2 * a)


def sequence(prior, low, high, k, order, paid, symmetric=False, split=False):
    """Return the order probability and the dense increment without adding the prior."""
    if symmetric and split:
        raise ValueError("choose one kernel")
    joint = defaultdict(F)
    mass = F(0)
    for _, _, _, chance, r, t in samples(prior, low, high, k, order, paid):
        mass += chance
        for i, ri in r.items():
            for j, tj in t.items():
                joint[i, j] += chance * ri * tj
    result = [F(0)] * len(prior)
    for (i, j), weight in joint.items():
        flow = weight * factor(paid[i], paid[j], high, symmetric, split)
        result[i] += flow
        result[j] -= flow
    return mass, tuple(value / mass for value in result)


MODES = ((False, False), (True, False), (False, True))


class StageTests(unittest.TestCase):
    def check_menu(self, prior, low, high, k, m):
        args = prior, low, high, k
        n = len(prior)
        labels = range(n)
        p = [F(w, sum(prior)) for w in prior]
        total = sum(prior[i] * m[i] for i in labels)
        pi = [F(prior[i] * m[i], total) for i in labels]
        truth = [pi[i] - p[i] for i in labels]
        pilots = defaultdict(F)
        products = defaultdict(lambda: defaultdict(F))
        endings = defaultdict(F)
        last = defaultdict(lambda: defaultdict(F))
        means = [[F(0)] * n for _ in MODES]
        risk = [F(0)] * len(MODES)
        limits = F(high - low, 2 * low), F(high - low, high + low), F(high - low, high)
        for d in range(1, n + 1):
            for order in permutations(labels, d):
                paid = {i: m[i] for i in order}
                paths = list(samples(*args, order, paid))
                for start, middle, stop, w, r, t in paths:
                    self.assertEqual(sum(r.values()), 1)
                    self.assertEqual(sum(t.values()), 1)
                    self.assertTrue(min(*r.values(), *t.values()) >= 0)
                    pilot = order[:start]
                    pilots[pilot] += w
                    key = pilot, order[:middle], stop
                    endings[key] += w
                    for j, v in t.items():
                        last[key][j] += w * v
                        for i, u in r.items():
                            products[pilot][i, j] += w * u * v
                for mode, flags in enumerate(MODES):
                    mass, delta = sequence(*args, order, paid, *flags)
                    self.assertEqual(sum(delta), 0)
                    self.assertLessEqual(sum(map(abs, delta)), 2 * limits[mode])
                    self.assertGreaterEqual(sum(m[i] * delta[i] for i in labels), 0)
                    for i in labels:
                        if i not in paid:
                            self.assertEqual(delta[i], 0)
                        means[mode][i] += mass * delta[i]
                        risk[mode] += mass * (delta[i] - truth[i]) ** 2
        self.assertEqual(sum(pilots.values()), 1)
        for pilot, w in pilots.items():
            for i in labels:
                for j in labels:
                    self.assertEqual(products[pilot][i, j], w * pi[i] * p[j])
        for key, w in endings.items():
            for j in labels:
                self.assertEqual(last[key][j], w * p[j])
        for mode, flags in enumerate(MODES):
            self.assertEqual(means[mode], truth)
            cap = sum(
                2 * pi[i] * p[j] * factor(m[i], m[j], high, *flags) ** 2
                for i in labels
                for j in labels
            )
            self.assertLessEqual(risk[mode] + sum(x**2 for x in truth), cap)
        return risk

    def test_joint_means(self):
        self.check_menu((1,), 1, 2, 3, (1,))
        self.check_menu((2, 1, 3), 1, 4, 4, (1, 2, 4))
        self.check_menu((1, 2, 1), 2, 3, 4, (3, 3, 2))
        top = 2**64 - 1
        self.check_menu((2, top - 3, 1), 1, top, 4, (top, 1, top - 1))
        with self.assertRaises(ValueError):
            sequence((1,), 1, 2, 3, (0,), {0: 1}, True, True)

    def test_product_of_means(self):
        args = (1, 1), 1, 2, 3
        paid = {0: 1, 1: 2}
        bad = F(0)
        for order in ((0, 1), (1, 0)):
            paths = list(samples(*args, order, paid))
            mass = sum(w for _, _, _, w, _, _ in paths)
            r = sum(w * y.get(1, 0) for _, _, _, w, y, _ in paths) / mass
            t = sum(w * y.get(1, 0) for _, _, _, w, _, y in paths) / mass
            wrong = r * (1 - t) / 4 + (1 - r) * t / 2
            for flags in MODES:
                chance, delta = sequence(*args, order, paid, *flags)
                self.assertEqual(chance, F(25, 54))
                self.assertEqual(delta[1], F(9, 50))
            if order == (0, 1):
                self.assertEqual((r, t), (F(18, 25), F(27, 50)))
                self.assertEqual(wrong, F(99, 625))
            bad += mass * wrong
        self.assertEqual(bad, F(91, 600))
        self.assertNotEqual(bad, F(1, 6))
        # At step six the full-order gain is at most log(2) minus x.
        x = F(36, 50)
        self.assertGreater(1 + x + x**2 / 2 + x**3 / 6, 2)

    def test_bucket_boundary(self):
        p = (1, 1, 1)
        direct, symmetric, split = self.check_menu(p, 50, 100, 3, (50, 51, 51))
        self.assertLess(direct, symmetric)
        self.assertGreater(split, F(116, 100) * direct)
        direct, symmetric, split = self.check_menu(p, 1, 10, 3, (1, 1, 10))
        self.assertLess(max(symmetric, split), F(66, 100) * direct)

    def test_rare_order(self):
        args = (1, 1, 1, 10**6), 1, 4, 3, (0, 1, 2)
        for flags, limit in zip(MODES, (F(3, 2), F(3, 5), F(3, 4)), strict=True):
            paid = {0: 2, 1: 4, 2: 1} if flags[1] else {0: 2, 1: 1, 2: 4}
            _, delta = sequence(*args, paid, *flags)
            self.assertGreater(max(delta), limit * F(9999, 10000))
            self.assertLess(min(delta), -limit * F(9999, 10000))

    def test_logit_step(self):
        args = (8, 1, 10), 1, 3, 3, (0, 1), {0: 2, 1: 3}
        truth = tuple(F(x, 551) for x in (72, 28, -100))
        for flags in MODES:
            _, delta = sequence(*args, *flags)
            self.assertEqual(delta[0], -delta[1])
            self.assertGreater(delta[1], 0)
            self.assertLess(sum(x * y for x, y in zip(truth, delta, strict=True)), 0)


if __name__ == "__main__":
    unittest.main()
