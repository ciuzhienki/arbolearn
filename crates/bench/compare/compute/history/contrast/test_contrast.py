"""Small exact witnesses for the assumptions behind two-sample regression."""

import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import product

import contrast as c
import verify


def policy(priors, values):
    weights = [p * F(2) ** q for p, q in zip(priors, values, strict=True)]
    return [x / sum(weights) for x in weights]


class Contrast(unittest.TestCase):
    def test_two_contexts(self):
        p = F(7, 8)
        seen = verify.observations(p, 1, 1)
        opposite = verify.observations(p, 1, -1)
        data, posterior = Counter(), Counter()
        for first, second in product(seen, repeat=2):
            good = seen[first] * seen[second]
            bad = opposite[first] * opposite[second]
            posterior[F(good - bad, good + bad)] += good
            k = a = z = 0
            for x, y, r, t in (first, second):
                k += int(x != y)
                a += (x - y) * (r - t) // 4
                z += (x + y) * (r + t) // 4
            data[k, a, z] += good
        self.assertEqual(data, c.counts(p, 1, 2))
        self.assertEqual(posterior, c.posterior(p, 1, 2))

    def test_free_intercept(self):
        for x, y, r, t in verify.observations(F(1, 2), 3, -1):
            u, v = F(2, 3) * x - r, F(2, 3) * y - t
            intercept = -(u + v) / 2
            self.assertEqual(
                (u + intercept) ** 2 + (v + intercept) ** 2, (u - v) ** 2 / 2
            )

    def test_no_distinct_pair(self):
        mass = sum(w for (k, _, _), w in c.counts(F(7, 8), 3, 4).items() if k == 0)
        self.assertEqual(F(mass, c.total(F(7, 8), 4)), F(25, 32) ** 4)
        self.assertEqual(c.fit(0, 0, 4, 1, F(0), 0), 0)
        self.assertEqual(c.fit(0, 0, 4, 1, F(1), 0), 4)

    def test_noise_in_contrasts(self):
        for p in c.PRIORS:
            obs = verify.observations(p, 0, 1)
            loss = sum(
                w * (2 * (x - y) - r + t) ** 2 for (x, y, r, t), w in obs.items()
            )
            self.assertEqual(F(loss, obs.total()), 8 * p * (1 - p) + 4)

    def test_zero_signal(self):
        obs = verify.observations(F(1, 2), 0, 0)
        moved = sum(w for (x, y, r, t), w in obs.items() if x != y and r != t)
        self.assertEqual(F(moved, obs.total()), F(5, 16))

    def test_support_and_mode(self):
        p = [F(1, 8), F(7, 8), F(0)]
        self.assertEqual(policy(p, (3, 3, 12)), p)
        self.assertEqual(policy(p, (1, -1, 12)), [F(4, 11), F(7, 11), F(0)])

    def test_noisy_policy_target(self):
        p = [F(1, 2)] * 2
        label = (policy(p, (4, 0))[0] + 3 * policy(p, (-1, 0))[0]) / 4
        self.assertEqual(label, F(33, 68))
        self.assertLess(label, p[0])
        self.assertGreater(F(4 - 3, 4), 0)

    def test_direct_projection(self):
        actions = [(1, F(3, 4)), (-1, F(1, 4))]
        slope = sum(prob * a * (a - 4) for a, prob in actions)
        self.assertEqual(slope, -1)
        self.assertEqual(c.fit(1, 1, 0, 1, F(0), 0), 1)

    def test_misspecified_contrast(self):
        states = [(F(1, 2), 14), (F(1, 4), -14)]
        weights = [p * (1 - p) for p, _ in states]
        fit = sum(w * t for w, (_, t) in zip(weights, states, strict=True)) / sum(
            weights
        )
        self.assertEqual(fit, 2)
        old = new = F(0)
        for p, slope in states:
            new_p = policy((p, 1 - p), (fit, -fit))[0]
            old += slope * (p - F(1, 2))
            new += slope * (new_p - F(1, 2))
        self.assertEqual(old, F(7, 2))
        self.assertEqual(new, F(448, 323))
        self.assertLess(new, old)


if __name__ == "__main__":
    unittest.main()
