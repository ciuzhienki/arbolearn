"""Deterministic tests and the 362-action examples in baselines.md."""

import unittest
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import exp, fsum, log, nextafter, prod

from baselines import cost, estimates, head, moments


def law(weights):
    return tuple(F(x, sum(weights)) for x in weights)


def error(x, y):
    return sum((a - b) ** 2 for a, b in zip(x, y, strict=True))


def examples():
    """The mathematical grid only. No network, recordings, or random stream."""
    n = 362
    unit = 1 << 24
    prior = [1] * n
    for beta, k in product((1, 4), (1, 4)):
        low, high = (round(exp(t * beta) * unit) for t in (-1, 1))
        for name, scores in (("flat", [unit] * n), ("last", [low] * (n - 1) + [high])):
            m = moments([low] * n, [high] * n, scores, k)
            e = estimates(prior, scores, k, m["queries"])
            yield beta, k, name, m, e


class Controls(unittest.TestCase):
    def test_prefix_cost_by_enumeration(self):
        prior = (2, 4, 2)
        p = law(prior)
        order = (1, 0, 2)
        for k in (1, 2, 4):
            for h in range(4):
                rows = sum(
                    prod(p[i] for i in sequence) * len(set(sequence + order[:h]))
                    for sequence in product(range(3), repeat=k)
                )
                budget = cost(prior, k, h)
                self.assertEqual(budget, rows)
                self.assertEqual(head(prior, k, budget), h)
                if h:
                    self.assertEqual(head(prior, k, nextafter(budget, 0)), h - 1)
        # Equal prior entries use their input order.
        stats = estimates(prior, (3, 1, 6), 1, cost(prior, 1, 2))
        self.assertEqual(stats["target_mass"], 0.4)

    def test_independent_scored_outputs(self):
        p = law((4, 3, 1))
        conditional = law((2, 5))
        joint = defaultdict(F)
        for base in product(range(3), repeat=2):
            options = [
                tuple(enumerate(conditional)) if i < 2 else ((i, F(1)),) for i in base
            ]
            for (i, a), (j, b) in product(*options):
                self.assertTrue({i, j} <= set(base) | {0, 1})
                joint[i, j] += a * b * p[base[0]] * p[base[1]]
        rho = law((2, 5, 1))
        self.assertEqual(
            joint, {(i, j): u * v for i, u in enumerate(rho) for j, v in enumerate(rho)}
        )

    def test_objective_and_dense_mixture(self):
        pts = (4, 3, 1)
        scores = (2, 5, 8)
        p, t, r = map(law, (pts, scores, (2, 5, 1)))
        e = estimates(pts, scores, 1, 2.5)
        self.assertEqual(e["h"], 2)
        self.assertEqual(e["head_cost"], 2.125)
        self.assertAlmostEqual(e["head_mse"], float(error(r, t)))
        self.assertAlmostEqual(e["prior_mse"], float(error(p, t)))
        q = [log(w / (x * (1 << 24))) for x, w in zip(pts, scores, strict=True)]
        for method, y in (("head", r), ("target", t)):
            raw = fsum((v - u) * s for u, v, s in zip(p, y, q, strict=True))
            kl = fsum(v * log(v / u) for u, v in zip(p, y, strict=True))
            self.assertAlmostEqual(e[method + "_lift"], raw)
            self.assertAlmostEqual(e[method + "_objective"], raw - kl)
        rate = F(5, 6)
        corrected = [x + (y - x) / rate for x, y in zip(p, t, strict=True)]
        for x, y, z in zip(p, t, corrected, strict=True):
            self.assertEqual((1 - rate) * x + rate * z, y)
        miss = (1 - rate) * error(p, t)
        self.assertAlmostEqual(e["mixed_mse"], float(miss))
        self.assertAlmostEqual(
            e["corrected_mse"], float(miss + rate * error(corrected, t))
        )
        self.assertLess(estimates((1, 1), (1, 9), 1, 1)["simplex_slack"], 0)

    def test_extreme_budgets(self):
        floor = estimates([1] * 3, [8, 1, 1], 1, 1.5)
        self.assertAlmostEqual(floor["support_floor"], 0.06)
        self.assertEqual(floor["h"], 0)
        self.assertEqual(floor["head_mse"], floor["prior_mse"])
        full = estimates([1] * 3, [8, 1, 1], 1, 3)
        self.assertEqual(full["head_mse"], 0)
        self.assertEqual(full["support_floor"], 0)
        self.assertEqual(full["head_objective"], full["target_objective"])
        self.assertEqual(head((2,), 4, 1), 1)
        self.assertEqual(moments([1], [9], [2], 4)["teacher_mse"], 0)

    def test_first_ticket_second_moment(self):
        # Recurse directly on the raw second moment for three actions.
        lo, hi, s = (1, 4, 2), (3, 6, 7), (2, 6, 3)
        t = law(s)
        num, den = F(sum(lo)), F(sum(hi))
        for a, b, w, pi in zip(lo, hi, s, t, strict=True):
            h = F(w - a, b - a)
            num += (b - a) * (h * h + 2 * h * (1 - h) * pi)
            den -= (b - a) * (1 - h) ** 2
        for k in (1, 4):
            m = moments(lo, hi, s, k)
            expected = (num / den - sum(x * x for x in t)) / k
            self.assertAlmostEqual(m["teacher_mse"], float(expected))
            self.assertAlmostEqual(m["tickets"], k * 16 / 7)
            self.assertLessEqual(m["inclusion_floor"], m["teacher_mse"])
            fixed = estimates(lo, s, k, m["queries"])
            self.assertLessEqual(fixed["support_floor"], m["inclusion_floor"] + 1e-15)

    def test_wide_examples(self):
        for beta, k, name, m, e in examples():
            n = 362
            self.assertAlmostEqual(
                m["inclusion_floor"] - e["corrected_mse"], 1 / m["queries"] - 1 / n
            )
            self.assertLess(e["corrected_mse"], m["teacher_mse"])
            self.assertEqual(e["head_lift"], 0)
            if beta == 1:
                self.assertLess(e["prior_mse"], m["inclusion_floor"])
            if beta == 4 and k == 4:
                self.assertGreater(e["simplex_slack"], 0)
            if name == "last":
                self.assertAlmostEqual(m["teacher_mse"], e["sample_mse"])
                if beta == 4:
                    self.assertGreater(e["target_lift"] / beta, 1.77)
                    self.assertGreater(e["prior_mse"], m["teacher_mse"])

    def test_integer_budget_near_a_jump(self):
        # Dropping the small deficit would buy one extra row.
        hi = 2**60
        score = (1, hi)
        budget = moments((1, 1), (hi, hi), score, 1)["queries"]
        self.assertEqual(float(budget), 2.0)
        self.assertEqual(budget, F(2 * hi, hi + 1))
        exact = estimates((1, 1), score, 1, budget)
        self.assertEqual(exact["h"], 1)
        self.assertGreater(exact["head_mse"], 0.49)

        weights = (71667872, 21745021, 21745021)
        lo = [x * 6171993 for x in weights]
        hi = [x * 45605201 for x in weights]
        budget = moments(lo, hi, lo, 1)["queries"]
        prefix = cost(weights, 1, 2)
        self.assertLess(budget, prefix)
        self.assertEqual(float(budget), float(prefix))
        self.assertEqual(head(weights, 1, budget), 1)

    def test_budget_above_one(self):
        lo = [2**70] * 49
        hi = [2**70 + 1] * 49
        budget = moments(lo, hi, lo, 1)["queries"]
        self.assertGreater(budget, 1)
        self.assertEqual(head([1] * 49, 1, budget), 0)

    def test_large_menu_budget(self):
        prior = [1] * 362
        low = round(exp(-10) * (1 << 24))
        high = round(exp(10) * (1 << 24))
        scores = [low] * 361 + [high]
        stats = moments([low] * 362, [high] * 362, scores, 4)
        self.assertLess(stats["queries"], 362)
        self.assertEqual(head(prior, 4, stats["queries"]), 361)

    def test_close_relative_gain(self):
        n = 10**12
        estimate = estimates([1, 1], (n - 1, n + 1), 1, 2)
        self.assertAlmostEqual(estimate["target_objective"] * n**2, 0.5)

    def test_validation(self):
        for args in (([], 1, 0), ([0], 1, 0), ([1], 0, 0), ([1], 1, 2)):
            with self.assertRaises(ValueError):
                cost(*args)
        for b in (0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                head([1, 1], 1, b)
        for s in ([1], [1, 0], [1, True], [1, 1.0]):
            with self.assertRaises(ValueError):
                estimates([1, 1], s, 1, 1.0)
        with self.assertRaises(ValueError):
            moments([1], [1], [1], 1)


if __name__ == "__main__":
    for beta, k, name, m, e in examples():
        print(beta, k, name, m, e)
    unittest.main()
