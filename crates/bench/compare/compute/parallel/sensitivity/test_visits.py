"""Independent policy, path and optimum checks without a timing run."""

import unittest
from collections import Counter
from decimal import Decimal as D
from decimal import localcontext
from functools import lru_cache
from itertools import product

import analysis as a
import visits as v
import witness


@lru_cache(256)
def steps(n, m, i, j, p, t):
    """Recompute the five one-visit decisions without the binary closed form."""
    x, y = D(i) / n, D(j) / m
    pi = (D(p), 1 - D(p))
    _, mass, slope = witness.solve((x, y), pi, D(t))
    k = n + m + 1
    scale = D(8 * max(n, m)).sqrt()
    w = (pi[0] * (x * scale).exp(), pi[1] * (y * scale).exp())
    left = w[0] / sum(w)
    prior = (
        pi
        if x == y
        else witness.solve((x, y), pi, abs(x - y) * D(k).sqrt() / (k + 2))[1]
    )

    def gain(weights):
        return weights[0] ** 2 / (n * (n + 1)) - weights[1] ** 2 / (m * (m + 1))

    def deficit(first):
        return k * first - n - (k * (1 - first) - m)

    scores = (
        gain(slope),
        gain(mass),
        deficit(mass[0]),
        deficit(left),
        deficit(prior[0]),
    )
    return tuple(1 if d > D("1e-24") else -1 if d < -D("1e-24") else 0 for d in scores)


def brute(k, rule, first, p, t):
    law = Counter()
    for outputs in product((0, 1), repeat=k):
        arms = [[outputs[0]], [outputs[1]]]
        mass = 1
        for j, bit in enumerate(outputs):
            if j < 2:
                arm = j
            else:
                step = steps(*map(len, arms), *map(sum, arms), p, t)[rule]
                arm = 0 if step > 0 or (step == 0 and first) else 1
                arms[arm].append(bit)
            x = (3, 10)[arm]
            mass *= x if bit else (16 - x)
        law[len(arms[0]), *map(sum, arms)] += mass
    return law


class Checks(unittest.TestCase):
    def test_closed_form(self):
        with localcontext() as ctx:
            ctx.prec = 40
            for x, y, p, t in product(
                (0, 0.25, 1), (0, 0.75, 1), a.PRIORS, a.PENALTIES
            ):
                raw, pi, w = witness.solve((D(x), D(y)), (D(p), 1 - D(p)), D(t))
                direct = v.policy(x, y, p, t)
                for observed, truth in zip(direct, (raw, pi[0], w[0]), strict=True):
                    self.assertAlmostEqual(observed, float(truth), delta=v.EPS)
        for p, t in ((0, 1), (1, 1), (0.5, 0), (0.5, -1)):
            with self.assertRaises(ValueError):
                v.policy(0.2, 0.4, p, t)

    def test_direct_history(self):
        with localcontext() as ctx:
            ctx.prec = 40
            for p, t in ((0.5, 0.5), (0.125, 0.125)):
                for index, rule in enumerate(v.ADAPTIVE):
                    for first in (True, False):
                        got = dict(v.histories(3, 10, p, t, (6,), rule, first))[6]
                        self.assertEqual(brute(6, index, first, p, t), got)

    def test_ideal_allocator(self):
        for x, y in ((1, 0), (0, 1), (1, 3), (0.25, 0.25), (0.19, 0.73)):
            for k in range(2, 18):

                def loss(n, x=x, y=y, k=k):
                    return x * x / n + y * y / (k - n)

                for first in (False, True):
                    n = v.optimal_count(k, x, y, first)
                    self.assertAlmostEqual(loss(n), min(map(loss, range(1, k))))

    def test_reversed_actions(self):
        for m in v.ADAPTIVE:
            forward = dict(v.histories(3, 10, 0.125, 0.5, (8,), m, True))[8]
            backward = dict(v.histories(10, 3, 0.875, 0.5, (8,), m, False))[8]
            self.assertEqual(
                forward, {(8 - n, j, i): w for (n, i, j), w in backward.items()}
            )

    def test_true_fixed_and_dynamic_limits(self):
        # Penalize too few successes. A privileged extra draw goes to the larger mean.
        loss = {h: float(h[1] + h[2] == 0) for h in v.states(3)}
        self.assertAlmostEqual(v.floor(4, 12, 3, loss), 0.75 * 0.25 * 0.25)
        for _, rows, ideal in a.experiment(0.5, 0.5, (4,)):
            self.assertLessEqual(ideal.adaptive, ideal.fixed + v.EPS)
            for m in ("Even", "Tuned"):
                r = rows[m]
                self.assertAlmostEqual(r.error, r.redraw)
                self.assertAlmostEqual(r.bias, r.redraw_bias)
                self.assertLessEqual(ideal.fixed, r.error + v.EPS)
            for entry in rows.values():
                self.assertGreaterEqual(entry.error + v.EPS, entry.bias**2)
                self.assertTrue(0 <= entry.hit <= 1)
                self.assertTrue(0 <= entry.return_ <= 1)

    def test_three_actions(self):
        cases = witness.three()
        slope, visits = cases["Slope"]
        self.assertAlmostEqual(float(visits[1]), 1.0)
        uniform, visits = cases["Even"]
        self.assertAlmostEqual(float(visits[0]), 1 / 3)
        self.assertAlmostEqual(float(uniform / slope), 5 / 6)


if __name__ == "__main__":
    unittest.main()
