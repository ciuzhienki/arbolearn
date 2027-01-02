"""Check discovery backups against generating functions and a single forward pass."""

import unittest
from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations

from tickets import _path, flow, sequence


def merged(prior, low, high, k, order, paid):
    """Extract coefficients for the pilot, then combine the two affine continuations."""
    s = F(low, high)
    v = 1 - s
    prior_mass = sum(prior)
    p = [F(prior[i], prior_mass) for i in order]
    x = [F(paid[i][0], high) for i in order]
    q = [F(paid[i][1]) for i in order]
    d = len(order)
    series = [s] + [0] * (k - 1)
    b = [F(0)]
    a = [F(0)]
    total = [F(0)]
    boundary = [F(1)]
    pilot = [F(0)]
    for i in range(d):
        b.append(b[-1] + p[i])
        a.append(a[-1] + p[i] * x[i])
        total.append(total[-1] + p[i] * x[i] * q[i])
        boundary.append(1 - v * b[-1])
        if i:
            series = [
                v * c + (s * series[j - 1] if j else 0) for j, c in enumerate(series)
            ]
        for j, c in enumerate(series):
            prev = series[j - 1] if j else 0
            series[j] = (c * p[i] + prev * s * b[-1]) / boundary[-1]
        pilot.append(series[k - 2])
    probability = series[-1]
    weights = {d: pilot[d] * s * b[d] / boundary[d]}
    suffix = s / boundary[d]
    for h in reversed(range(1, d)):
        suffix *= p[h] / boundary[h]
        weights[h] = pilot[h] * suffix
        suffix *= v

    first = second = carry = F(0)
    for h in range(1, d):
        carry += weights[h]
        anchor = total[h] / a[h]
        gap = boundary[h]
        excess = a[h] - s * b[h]
        cap = a[h] + 1 - b[h]
        end = boundary[d] if h + 1 == d else 0
        pass_on = (1 - end) * gap * (1 - x[h]) / (v * cap)
        value = (excess * anchor + gap * x[h] * q[h]) / (excess + gap * x[h])
        first += carry * (1 - pass_on) * value
        second += carry * (excess * anchor / cap + (gap / cap - pass_on) * q[h])
        carry *= pass_on
    tail = (carry + weights[d]) * total[d] / a[d]
    results = (probability, (first + tail) / probability, (second + tail) / probability)
    return results, weights, boundary[d]


class DiscoveryTests(unittest.TestCase):
    def test_final_discovery_can_end_the_list(self):
        args = (1, 1, 1), 1, 2, 2, (0, 1)
        paid = {0: (2, 0), 1: (1, 1)}
        self.assertEqual(
            flow(*args),
            {(1, True): F(1, 25), (1, False): F(1, 50), (2, None): F(1, 40)},
        )
        self.assertEqual(sequence(*args, paid), (F(17, 200), F(565, 1071), F(5, 9)))

    def test_all_orders(self):
        top = 2**64 - 1
        menus = [
            ((1,), 1, 4, (3,)),
            ((1, 4, 2), 2, 7, (2, 7, 4)),
            ((5, 1, 2), 1, 9, (1, 1, 1)),
            ((1, 2, 3), 3, 4, (4, 4, 4)),
            ((1, top - 4, 3), 1, top, (top, top - 1, 1)),
            ((1, 3, 2, 2), 2, 7, (6, 2, 5, 3)),
        ]
        for p, low, high, m in menus:
            for k in (2, 4):
                with self.subTest(prior=p, k=k):
                    self.check_menu(p, low, high, k, m)

    def check_menu(self, p, low, high, k, m):
        labels = range(len(p))
        q = [F(-1), F(1), F(1, 7), F(-3, 5)]
        pilots = defaultdict(lambda: [F(0)] * 3)
        mass = first = second = F(0)
        for size in range(1, len(p) + 1):
            for order in permutations(labels, size):
                args = p, low, high, k, order
                paid = {i: (m[i], q[i]) for i in order}
                joint = flow(*args)
                expected, weights, end = merged(*args, paid)
                prob, y, z = sequence(*args, paid)
                self.assertEqual((prob, y, z), expected)
                self.assertEqual(joint[size, None], weights[size])
                for h in range(1, size):
                    self.assertEqual(joint[h, True], weights[h] * end)
                    self.assertEqual(joint[h, False], weights[h] * (1 - end))
                scores = [q[i] for i in order]
                self.assertTrue(min(scores) <= min(y, z) <= max(y, z) <= max(scores))
                for (h, stop), weight in joint.items():
                    left, right = _path(p, low, high, order, paid, h, stop)
                    self.assertTrue(min(scores) <= left <= max(scores))
                    self.assertTrue(min(scores) <= right <= max(scores))
                    sums = pilots[order[:h]]
                    sums[0] += weight
                    sums[1] += weight * left
                    sums[2] += weight * right
                mass += prob
                first += prob * y
                second += prob * z
        target = sum(p[i] * m[i] * q[i] for i in labels) / sum(
            p[i] * m[i] for i in labels
        )
        self.assertEqual((mass, first, second), (1, target, target))
        for weight, left, right in pilots.values():
            self.assertEqual((left, right), (weight * target,) * 2)


if __name__ == "__main__":
    unittest.main()
