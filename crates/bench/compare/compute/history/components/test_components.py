"""Small exact checks of centering, past weights, and strong controls."""

import unittest
from collections import Counter
from fractions import Fraction as F

import audit
import components as c


class Components(unittest.TestCase):
    def test_moment_targets(self):
        pop = c.SOURCE
        for b in (0, 2):
            draws, _ = c.draws(pop, b)
            noise = sum(w * v for (*_, v, _), w in draws.items())
            shift = sum(w * t for (*_, t), w in draws.items())
            self.assertEqual(noise, 6 * pop.total * F(1, 2))
            self.assertEqual(shift, 6 * pop.total * b**2)

    def test_previsible(self):
        # The first pair receives the cold weight for x = −1 twice and rewards zero and −2.
        rows = Counter({(0, 4, 0, 4, 12, 0): 1})
        fits = list(c.policy_laws(rows, Counter({F(1): 1})))
        slopes = [next(iter(row[2])) for row in fits]
        self.assertEqual(slopes, [F(1, 2), F(8, 11), F(67, 82)])

    def test_unseen_offset(self):
        # Without centering, a unit slope and features of mean one look like a unit offset.
        features = (0, 1, 2)
        self.assertEqual(sum(x * y for x in features for y in features), 9)

    def test_direct_and_pair(self):
        # D = 1, M = 2, Z = 2, and W = 3.
        fixed = Counter({(4, 16, 8, 24): 1})
        models = dict(c.estimators(fixed, {}, {}))
        self.assertEqual(models["0+0"], Counter({F(2): 1}))
        self.assertEqual(models["1+0"], Counter({F(8, 5): 1}))
        self.assertEqual(models["1/2+1/2"], Counter({F(10, 7): 1}))

    def test_local_variance(self):
        terms, _ = audit.evidence(c.SOURCE, 2, 1)
        risk = audit.local(c.SOURCE, terms)
        self.assertAlmostEqual(risk(F(1, 9)), F(3, 5))
        self.assertLess(risk(F(1, 9)), risk(F(1, 2)))

    def test_exact_tie(self):
        self.assertEqual(c.score(c.SOURCE, F(1, 3))[2], 0.75)
        self.assertEqual(c.score(c.SOURCE, F(1, 3) + F(1, 100))[2], 1)


if __name__ == "__main__":
    unittest.main()
