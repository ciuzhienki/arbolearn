"""Small integer menus for the two projection certificates."""

import unittest
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F
from itertools import product


def normalize(weights):
    total = sum(weights)
    return tuple(D(w) / total for w in weights)


def dot(p, q):
    return sum(x * y for x, y in zip(p, q, strict=True))


def kl(p, q):
    return sum(x * (x / y).ln() for x, y in zip(p, q, strict=True))


def posterior(prior, paid, fill):
    return normalize([p * paid.get(i, fill) for i, p in enumerate(prior)])


def centers(prior, paid):
    """Return the arithmetic and tilted geometric means in multiplier units."""
    mass = sum(prior[i] for i in paid)
    total = sum(prior[i] * m for i, m in paid.items())
    moment = sum(prior[i] * m * D(m).ln() for i, m in paid.items())
    return D(total) / mass, (moment / total).exp()


def project(prior, paid):
    """Return the forward and reverse policies using only public counts and paid replies."""
    if not paid:
        return (normalize(prior),) * 2
    a, c = centers(prior, paid)
    return posterior(prior, paid, c), posterior(prior, paid, a)


def floors(prior, paid):
    """Log-free lower bounds, with exact rational arithmetic."""
    mass = sum(prior[i] for i in paid)
    tau = F(mass, sum(prior))
    a = F(sum(prior[i] * m for i, m in paid.items()), mass)
    forward = reverse = F(0)
    for i, m in paid.items():
        square = F(prior[i], 2 * mass) * (m - a) ** 2
        forward += square / (a * max(a, m))
        reverse += square / max(a, m) ** 2
    t = tau * (1 - 1 / (1 + forward + forward**2 / 2))
    return 2 * t / (2 - t), tau * reverse


def gains(student, q, target):
    forward = dot(target, [(y / x).ln() for x, y in zip(student, q, strict=True)])
    return forward, kl(student, target) - kl(q, target)


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(localcontext()).prec = 150

    def close(self, x, y):
        self.assertLessEqual(abs(x - y), D("1e-120"))

    def test_integer_worlds(self):
        p = (2, 3, 4, 1)
        paid = {0: 2, 2: 4}
        u = normalize(p)
        a, c = centers(p, paid)
        forward, reverse = project(p, paid)
        lo, hi = D(1), D(4)
        low, high = (posterior(p, paid, x) for x in (lo, hi))
        theta = (c - lo) / (hi - lo)
        totals = [sum(w * paid.get(i, x) for i, w in enumerate(p)) for x in (hi, c)]
        mix = theta * totals[0] / totals[1]
        log_mix = (a / lo).ln() / (hi / lo).ln()
        best, dual = kl(forward, u), kl(u, reverse)
        worlds = [
            normalize((4, 3 * i, 16, j)) for i, j in product(range(1, 5), repeat=2)
        ]
        for target in worlds:
            self.close(gains(u, forward, target)[0], best)
            self.close(gains(u, reverse, target)[1], dual)
        for q in (u, forward, reverse, normalize((1, 2, 3, 4))):
            left, right = gains(u, q, low), gains(u, q, high)
            self.close(left[0] + mix * (right[0] - left[0]), best - kl(forward, q))
            self.close(left[1] + log_mix * (right[1] - left[1]), dual - kl(q, reverse))
        tilt = kl(normalize((4, 16)), normalize((2, 4)))
        worst = min(gains(u, reverse, target)[0] for target in worlds)
        self.close(worst, (high[0] + high[2]) * tilt)
        self.close(
            best - worst,
            kl(forward, reverse) + (forward[0] + forward[2] - high[0] - high[2]) * tilt,
        )
        self.assertGreater(best, worst)
        reverse_worst = min(gains(u, forward, target)[1] for target in worlds)
        extra = sum(forward[i] - u[i] for i in (1, 3))
        self.close(dual - reverse_worst, kl(forward, reverse) + extra * (a / lo).ln())
        self.assertGreater(dual, reverse_worst)
        for bound, gain in zip(floors(p, paid), (best, dual), strict=True):
            self.assertLess(0, bound)
            self.assertLess(bound, gain)

    def test_integer_limit(self):
        top = 2**64 - 1
        p = (1, 1, top - 2)
        paid = {0: top - 1, 1: top}
        u = normalize(p)
        forward, reverse = project(p, paid)
        for bound, gain in zip(
            floors(p, paid), (kl(forward, u), kl(u, reverse)), strict=True
        ):
            self.assertGreater(gain, D("3e-59"))
            self.assertLess(gain, D("5e-59"))
            self.assertLess(bound, gain)
            self.assertGreater(bound, gain * D("0.99999"))
        for unknown in (1, top // 2, top):
            target = posterior(p, paid, unknown)
            self.close(gains(u, forward, target)[0], kl(forward, u))
            self.close(gains(u, reverse, target)[1], kl(u, reverse))

    def test_boundaries_and_bias(self):
        p = (1, 1)
        u = normalize(p)
        target = normalize((1, 2))
        for paid in ({}, {0: 1}, {1: 2}, {0: 2, 1: 2}):
            for q in project(p, paid):
                self.close(kl(u, q), 0)
        self.assertNotEqual(u, target)
        for q in project(p, {0: 1, 1: 2}):
            self.close(kl(target, q), 0)
        self.assertEqual(project((5,), {0: 3}), ((D(1),),) * 2)

    def test_score_order(self):
        # Multipliers equal 2 to the power of five times the score.
        p = (1, 1, 6)
        scores = (D("0.8"), D(1), D(0))
        forward, reverse = project(p, {0: 16, 1: 32})
        baseline = dot(normalize(p), scores)
        self.assertLess(dot(forward, scores), baseline)
        self.assertLess(baseline, dot(reverse, scores))
        self.close(dot(reverse, scores), D(7) / 30)
        target = normalize((16, 32, 6))
        self.assertLess(gains(normalize(p), forward, target)[1], 0)

    def test_clipped_student(self):
        # Uniform counts, paid first multiplier 2, others in [1,4]. The last slot is free at both optima.
        student = normalize((8, 1, 32, 12))
        for direction, scale in enumerate((D(2) ** (-D(2) / 7), D(28) / 41)):
            weights = (2, 1, 4, 3 * scale)
            candidate = normalize(weights)
            guarantee = (
                (scale * 53 / (4 * sum(weights))).ln()
                if direction == 0
                else (41 * scale.ln() + 30 * D(2).ln()) / 53
            )
            worlds = [normalize((2, *m)) for m in product(range(1, 5), repeat=3)]
            observed = min(gains(student, candidate, w)[direction] for w in worlds)
            self.close(guarantee, observed)
            self.close(
                guarantee, (kl(candidate, student), kl(student, candidate))[direction]
            )
            self.assertGreater(guarantee, 0)


if __name__ == "__main__":
    unittest.main()
