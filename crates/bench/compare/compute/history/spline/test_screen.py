"""Independent ordered observations and exact integration on every affine piece."""

import unittest
from itertools import pairwise, product
from math import prod

from screen import LAWS, panel
from spline import Sketch


def value(net, x):
    return sum(w * (1 if c is None else max(x - c, 0)) for c, w in net)


def product_integral(points, a, b):
    total = 0.0
    for x, y in pairwise(points):
        total += (y - x) * ((2 * a(x) + a(y)) * b(x) + (a(x) + 2 * a(y)) * b(y)) / 6
    return total


def regret(net, target):
    knots = sorted({0, 1} | {c for c, _ in net + target if c is not None})

    def difference(x):
        local = 0.25 + value(net, x) / 2
        correct = 0.25 + value(target, x) / 2
        assert 0 <= local <= 1
        return local - correct

    # The two policies disagree at prices between these two costs.
    return product_integral(knots, difference, difference) / 2


class Tests(unittest.TestCase):
    def test_projection(self):
        for h in (1, 2, 3, 8):
            for a, b, v in (
                (1, -0.37, 2),
                (-3, 0.723, 1),
                (-1, 2, -1),
                (0, -1, 3),
                (1, 2, 2),
            ):
                sk = Sketch(h)
                sk.add(a, b, v)
                fitted = sk.network()
                knots = [i / h for i in range(h + 1)]
                exact = [v * max(a * x + b, 0) for x in knots]
                for old, new in zip(exact, sk.nodes(False), strict=True):
                    self.assertAlmostEqual(old, new, places=12)
                if a and 0 < -b / a < 1:
                    knots = sorted({*knots, -b / a})

                def residual(x, fitted=fitted, v=v, a=a, b=b):
                    return value(fitted, x) - v * max(a * x + b, 0)

                for i in range(h + 1):

                    def hat(x, h=h, i=i):
                        return max(1 - abs(x * h - i), 0)

                    self.assertAlmostEqual(
                        product_integral(knots, residual, hat), 0, places=12
                    )

    def test_invariance(self):
        a, b = Sketch(4), Sketch(4)
        for x, y, w in ((1, -0.15, 2), (-2, 1.0, -0.5)):
            a.add(x, y, w)
        for x, y, w in ((-8, 4, -0.125), (0.5, -0.075, 4)):
            b.add(x, y, w)
        for left, right in zip(a.nodes(), b.nodes(), strict=True):
            self.assertAlmostEqual(left, right, places=12)

    def test_ordered(self):
        for name in ("Wide", "Smooth", "Skew"):
            caps, masses = LAWS[name]
            x = [(a / 12, m / sum(masses)) for a, m in zip(caps, masses, strict=True)]
            for row in panel(name, 2, (2,)):
                target = (
                    x
                    if row["contract"] == "individual"
                    else [(sum(c * w for c, w in x), 1)]
                )
                methods = ("raw", "sort", "mean", "all", "cell", "project", "grid")
                total = dict.fromkeys(methods, 0.0)
                for sample in product(x, repeat=4):
                    p = prod(q for _, q in sample)
                    cs = [c for c, _ in sample]
                    ordered = sorted(cs[:2]) + sorted(cs[2:])
                    sk = Sketch(2)
                    for c in cs:
                        sk.add(1, -c, 0.25)
                    nets = {
                        "raw": [((cs[j] + cs[j + 2]) / 2, 0.5) for j in range(2)],
                        "sort": [
                            ((ordered[j] + ordered[j + 2]) / 2, 0.5) for j in range(2)
                        ],
                        "mean": [(sum(cs) / 4, 1)],
                        "all": [(c, 0.25) for c in cs],
                        "cell": [],
                        "project": sk.network(),
                        "grid": sk.network(False),
                    }
                    for side in (False, True):
                        part = [c for c in cs if (c >= 0.5) == side]
                        if part:
                            nets["cell"].append((sum(part) / len(part), len(part) / 4))
                    for method, net in nets.items():
                        total[method] += p * regret(net, target)
                for method, actual in total.items():
                    self.assertAlmostEqual(actual, row[method], places=10)

    def test_floor(self):
        # A nonuniform weight at two histories leaves the same lower bound valid.
        for row in panel("Skew", 2, (2,)):
            if row["contract"] != "individual":
                continue
            caps, masses = LAWS["Skew"]
            x = [(a / 12, m / sum(masses)) for a, m in zip(caps, masses, strict=True)]
            for w in (0.0, 0.25, 0.5):
                total = 0.0
                for sample in product(x, repeat=4):
                    p = prod(q for _, q in sample)
                    cs = [c for c, _ in sample]
                    fits = [
                        [(w * cs[i] + (1 - w) * cs[2 + (i ^ j)], 0.5) for i in (0, 1)]
                        for j in (0, 1)
                    ]
                    total += p * min(regret(f, x) for f in fits)
                self.assertGreaterEqual(total + 1e-10, row["bound"])


if __name__ == "__main__":
    unittest.main()
