"""Post hoc check of the local weight when noise and feature scales can vary."""

import unittest
from fractions import Fraction as F
from itertools import product

import components as engine


def enumerate_pair(states):
    # States have equal mass. Each action receives its own noise amplitude.
    for actions in states:
        x, counts, amplitudes, level = actions
        p = [F(count, sum(counts)) for count in counts]
        second = sum(w * a * a for w, a in zip(p, x, strict=True))
        if sum(w * a for w, a in zip(p, x, strict=True)):
            raise ValueError("nonzero prior feature mean")
        for i, j in product(range(len(x)), repeat=2):
            mass = p[i] * p[j] / (16 * len(states))
            for a, b, c, d in product((-1, 1), repeat=4):
                u = level + (a + b) * amplitudes[i]
                v = level + (c + d) * amplitudes[j]
                r, t = x[i] + u, x[j] + v
                noise = (r - t) ** 2 / (4 * p[i]) if i == j else F(0)
                yield (
                    mass,
                    second,
                    noise,
                    r * t,
                    (x[i] - x[j]) * (u - v),
                    (x[i] + x[j]) * (u + v),
                )


def optima(states):
    # Minimize the normalized square with variable k = ρ / (1 + ρ).
    v = t = scaled_v = scaled_t = numerator = denominator = F(0)
    for mass, second, noise, level, a, b in enumerate_pair(states):
        v += mass * noise
        t += mass * level
        scaled_v += mass * second * noise
        scaled_t += mass * second * level
        numerator += mass * a * (a - b)
        denominator += mass * (a - b) ** 2
    return (
        v / (v + t),
        scaled_v / (scaled_v + scaled_t),
        numerator / (denominator - numerator),
    )


class Identity(unittest.TestCase):
    def test_action_noise(self):
        asymmetric = ((-1, 0, 2), (2, 1, 1), (1, 0, 2), 2)
        self.assertEqual(optima([asymmetric]), (F(3, 11),) * 3)

    def test_context_scale(self):
        def state(size, level):
            return (-size, size), (1, 1), (1, 1), level

        a = optima([state(1, 2), state(3, 0)])
        b = optima([state(1, 0), state(3, 2)])
        self.assertEqual(a, (F(1, 3), F(5, 7), F(5, 7)))
        self.assertEqual(b, (F(1, 3), F(5, 23), F(5, 23)))

    def test_asymptotic_factors(self):
        cases = [
            (engine.SOURCE, F(499, 504), F(4, 45)),
            (engine.SHIFT, F(998516, 938961), F(162, 1105)),
        ]
        for pop, expected_curvature, expected_reduction in cases:
            x = pop.x
            curvature = F(0)
            for s in (-1, 1):
                w = [a * F(2) ** (s * b) for a, b in zip(pop.masses, x, strict=True)]
                for i, j in product(range(3), repeat=2):
                    curvature += w[i] * w[j] * (x[i] - x[j]) ** 2 / (4 * sum(w) ** 2)
            self.assertEqual(curvature, expected_curvature)
            second = F(
                sum(a * b * b for a, b in zip(pop.masses, x, strict=True)),
                sum(pop.masses),
            )
            v = F(pop.noise**2, 2)
            loss = []
            for shift in (F(0), F(pop.offset**2, 2), F(pop.offset**2)):
                weight = v / (v + shift)
                loss.append(
                    2 * (v + (v + shift) * weight**2) / (second * (1 + weight) ** 2)
                )
            self.assertEqual(loss[1] - (loss[0] + loss[2]) / 2, expected_reduction)

    def test_reject_mean(self):
        with self.assertRaises(ValueError):
            optima([((0, 1), (1, 1), (1, 1), 0)])


if __name__ == "__main__":
    unittest.main()
