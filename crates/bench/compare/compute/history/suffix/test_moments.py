"""Independent small, exact checks of the moment summaries and stopping clocks."""

import unittest
from fractions import Fraction as F

from clocks import ISOLATED, RANGES, SPARSE, alternating, dates, floor, queries, scores
from moments import History, basis, norms
from rank import counting, rank, uniform_columns


def projection(path, size):
    """Fit a monomial regression by elimination, without discrete polynomials."""
    p = min(size, len(path))
    system = [
        [sum(F(i) ** (a + b) for i in range(len(path))) for b in range(p)]
        + [sum(F(i) ** a * x for i, x in enumerate(path))]
        for a in range(p)
    ]
    for j in range(p):
        row = system[j] = [v / system[j][j] for v in system[j]]
        for k in range(p):
            if k != j:
                system[k] = [
                    v - system[k][j] * u for v, u in zip(system[k], row, strict=True)
                ]
    return [
        sum(row[-1] * i**j for j, row in enumerate(system)) for i in range(len(path))
    ]


def history(path, size):
    model = History.empty(size)
    for x in path:
        model.retire(x)
    return model


class Moments(unittest.TestCase):
    def test_basis(self):
        for n in range(25):
            for a in range(3):
                for b in range(3):
                    dot = sum(basis(n, i)[a] * basis(n, i)[b] for i in range(n))
                    self.assertEqual(dot, norms(n)[a] if a == b else 0)

    def test_short_prefixes_recovery_and_all_suffixes(self):
        for size in (2, 3):
            model = History.empty(size)
            path = []
            for n in range(18):
                now = F((n**3 + n + 7) % 23, 11)
                exact = projection(path, size)
                energy = sum((x - y) ** 2 for x, y in zip(path, exact, strict=True))
                self.assertEqual(model, history(path, size))
                self.assertEqual(model.residual, energy)
                saved = History(model.values, model.count, model.residual)
                for begin in range(n + 1):
                    w = (0,) * begin + (1,) * (n + 1 - begin)
                    est, radius2 = model.query(now, w)
                    self.assertEqual(est, (sum(exact[begin:]) + now) / sum(w))
                    self.assertLessEqual(
                        (est - (sum(path[begin:]) + now) / sum(w)) ** 2, radius2
                    )
                self.assertEqual(saved, model)
                model = saved
                model.retire(now)
                path.append(now)

    def test_polynomial_controls_and_exact_queries(self):
        for size in (2, 3):
            for t in (252, 287, 503, 671):
                path = [
                    i ** (size - 1) - i - 4 if size == 3 else 3 * i + 1
                    for i in range(t + 1)
                ]
                model = history(path[:-1], size)
                self.assertEqual(model.residual, 0)
                for w in queries(t).values():
                    direct = sum(x * y for x, y in zip(path, w, strict=True))
                    self.assertEqual(model.query(path[-1], w), (F(direct, sum(w)), 0))
                path = [(19 * i + 7) % 17 for i in range(t + 1)]
                model = history(path[:-1], size)
                for name in ("Mean", "Triangle"):
                    w = queries(t)[name]
                    direct = sum(x * y for x, y in zip(path, w, strict=True))
                    self.assertEqual(model.query(path[-1], w), (F(direct, sum(w)), 0))

    def test_equal_summaries_opposite_actions_tight_bound(self):
        w = (0,) * 7 + (1,) * 5
        for size in (2, 3):
            p = projection(w[:-1], size)
            r = [x - y for x, y in zip(w[:-1], p, strict=True)]
            model = history(r, size)
            self.assertEqual(model, history([-x for x in r], size))
            mean, radius2 = model.query(0, w)
            actual = sum(r[7:]) / sum(w)
            self.assertEqual(mean, 0)
            self.assertGreater(actual, 0)
            self.assertEqual(actual**2, radius2)
            # Scores (+parameter, -parameter) have opposite winners on the two paths.
            # Translate both paths. The same radius now certifies the first action.
            shifted = history([x + 1 for x in r], size)
            value, bound2 = shifted.query(1, w)
            self.assertEqual((value, bound2), (1, radius2))
            self.assertGreater(value**2, bound2)

    def test_clock_contract_and_disjoint_prefixes(self):
        for stops, isolated in zip(RANGES, ISOLATED, strict=True):
            for t in stops:
                when = dates(t)
                self.assertEqual((len(set(when)), when[-1], sum(when)), (9, t, 6 * t))
                self.assertEqual(when, tuple(sorted(when)))
                remainders = [t * i - 12 * j for i, j in enumerate(when, 4)]
                self.assertLess(max(remainders) - min(remainders), 13)
                self.assertEqual(sum(remainders), 0)
                for i, r in enumerate(remainders):
                    self.assertNotIn(r - 12, remainders[i + 1 :])
            older = [i for t in isolated for i in dates(t)[:-1]]
            self.assertEqual(len(set(older)), 8 * len(isolated))
            self.assertLess(max(older), stops.start - 1)

    def test_alternation_and_sparse_weights(self):
        self.assertEqual(sum(SPARSE["E4"]), 4**8)
        for t in (336, 672):
            self.assertTrue(all(i % 2 == 0 for i in dates(t)))
            value, bound2 = alternating(t)
            self.assertGreater((1 - value) ** 2, F(1, 2))
            self.assertLessEqual((1 - value) ** 2, bound2)

    def test_supplementary_rank_and_capacity(self):
        for stops, levels in zip(RANGES, (3, 2), strict=True):
            self.assertEqual(len(uniform_columns(stops)), len(stops))
            for name in ("U9", "S7", "E4"):
                self.assertEqual(rank(stops, SPARSE[name]), len(stops))
            self.assertEqual(counting(stops, levels), F(1, 9 * (levels - 1)))
        with self.assertRaises(ValueError):
            counting(RANGES[0], 2)

    def test_short_linear_lower_bound(self):
        stops = range(252, 267)
        actual = scores(stops)
        for name, weights in SPARSE.items():
            low2, low3 = floor(stops, weights)
            self.assertGreater(low3, 0)
            self.assertLess(low3, low2)
            self.assertLessEqual(low2, actual[name][-2])
            self.assertLessEqual(low3, actual[name][-1])


if __name__ == "__main__":
    unittest.main()
