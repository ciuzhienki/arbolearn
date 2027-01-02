"""Small offline checks for the continuous decision comparison."""

import unittest
from itertools import product
from math import exp, fsum, log, pi, sqrt, tan
from unittest.mock import patch

from ledger import Trial, validate
from oracle import target, verified
from plans import CHEAP, CONTROL, FRESH, PYTHON, Play, aliases, python
from plant import GAMMA, Case, Integral, Model, Point, cases, edge, mix
from summary import critical, primary
from two import diagnostic, inner, root_key

EXAMPLE = Case(0, 0.7, 0.75, 1.0, 0.0, 0, 1, 1, 1)


class Control(unittest.TestCase):
    def test_labels(self):
        for c in cases(bytes(16), 7):
            model = Model(c)
            root = model.menu(model.start(), c.key)
            ref = verified(c, root)
            self.assertAlmostEqual(ref.loss(ref.optimum + 0.5), 1)
            self.assertAlmostEqual(
                target(c._replace(noisy=0), c.x, c.y).optimum, ref.optimum
            )
            self.assertLessEqual(ref.best, 0)
        # With no persistence the current control affects just one later state.
        for delay in (0, 1):
            c = EXAMPLE._replace(a=0, delay=delay, noisy=0)
            ref = target(c, 1, 0)
            self.assertEqual(ref.optimum, 0)
            self.assertAlmostEqual(
                ref.value(1), -(1.25 + GAMMA ** (1 + delay) * c.b**2) / 32
            )

    def test_gaussian_integral(self):
        for delay, beta in product((0, 1), (10, 160)):
            c = EXAMPLE._replace(delay=delay, y=delay / 3)
            model = Integral(c)
            p = model.start()

            def expected(z, p=p, c=c, delay=delay):
                u = p.mean + 0.5 * z
                x = c.a * p.x + (p.y if delay else c.b * u)
                y = c.b * u if delay else 0
                leaf = -fsum((x + w) ** 2 + y**2 for w in (-0.25, 0.25)) / 32
                return -(p.x**2 + u * u / 4) / 32 + GAMMA * leaf

            integral = (
                fsum(
                    exp(beta * expected(j / 50) - (j / 50) ** 2 / 2)
                    for j in range(-500, 501)
                )
                / 50
                / sqrt(2 * pi)
            )
            self.assertAlmostEqual(
                model.ratio(p, p.mean + 0.5, beta),
                beta * expected(1) - log(integral),
                places=11,
            )

    def test_sampling_and_costs(self):
        self.assertEqual(mix(0), 0xE220A8397B1DCDAF)
        c = EXAMPLE
        model = Model(c)
        root = model.menu(model.start(), c.key)
        self.assertAlmostEqual(root.actions[0], 0.2224939360437571)
        for visit in (0, 1, 2):
            self.assertEqual(edge(c.key, 2), root_key(c.key, 2, visit, False))
            self.assertEqual(
                edge(c.key, 2) == root_key(c.key, 2, visit, True), visit == 0
            )
        for b, methods in ((198, (*CHEAP, *PYTHON, *FRESH)), (774, ("Flat9", "Raw16"))):
            for m in methods:
                p = python(c, root.actions, b, m)
                validate(p, b, m)
                with self.assertRaises(ValueError):
                    validate(p._replace(rows=p.rows + 1), b, m)
        for name, alias in aliases(c._replace(critic=0)).items():

            def get(m):
                return python(c._replace(critic=0), root.actions, 198, m)[:-1]

            self.assertEqual(get(name), get(alias))

    def test_parent_order(self):
        node = Point(0.0, 0.0, 0.0, 0.0)

        class Tape:
            def __init__(self):
                self.samples = iter([-1, -4] + [0] * 6 + [1, 3] + [0] * 6)

            def sample(self, _p, _k):
                return next(self.samples)

            def advance(self, _p, u, _k):
                return u, node

        # Only identifier zero survives at four. The last two draws cannot affect values.
        ratio = exp(-20)
        q = -1 + GAMMA**4 * (ratio + 3) / (1 + ratio) / 2
        expected = (q - 4 * exp(100 * (-4 - q))) / (1 + exp(100 * (-4 - q)))
        for last in (0.0, 0.99):
            with patch("two.uniform", side_effect=[0.0, 0.0, last, last]):
                f = inner(Tape(), node, 0, 1, 0, 2, "Raw", 1)
            self.assertEqual((f.mid_mask, f.last_mask), (1, 1))
            self.assertAlmostEqual(f.value, expected)

    def test_horizon_shift(self):
        def loss(n):
            return -fsum(GAMMA**i for k in range(n) for i in range(k + 1)) / (32 * n)

        a, b = (1.3 * loss(n) for n in (4, 8))
        original, early, shifted, *_ = diagnostic([a] * 3, [a, b, b], 6, 100)
        self.assertGreater(original, loss(8))
        self.assertLess(early, loss(4))
        self.assertAlmostEqual(shifted, b)
        with self.assertRaises(ValueError):
            diagnostic([0], [0], 0, 100)

    def test_block_gate(self):
        self.assertAlmostEqual(critical(1, 0.05), tan(0.475 * pi), places=10)
        self.assertAlmostEqual(critical(39), 2.61886373186, places=9)
        for failures in (1, 2):
            rows = []
            for i, plant, prior, critic in product(
                range(40), range(2), range(2), range(2)
            ):
                c = EXAMPLE._replace(delay=plant, prior=prior, critic=critic, noisy=0)
                base = Play(0, 15, 198, 199, 0, 0, 1, 198, (), 1)
                other = 2 if i < failures and not (plant or prior or critic) else 1
                methods = {m: base for m in (*CONTROL, *CHEAP)}
                methods["new"] = base._replace(action=other)
                rows.append(
                    Trial(i, c, 198, (2.5, 2.0, 3.6, 4.0, 0.0), 1.0, 0.0, methods)
                )
            self.assertEqual(primary(rows, "new", "T16")[-1], int(failures == 1))


if __name__ == "__main__":
    unittest.main()
