"""Run small independent checks without archived outcomes or a compiler."""

import json
import unittest
from itertools import product

from gather import checked
from methods import HERE, Decision, python_methods, run_python
from panel import Case, signature
from summary import compare, critical, primary
from tasks import (
    ACTIONS,
    BUDGETS,
    END,
    ONES,
    TASKS,
    Table,
    forecast,
    graph,
    instance,
    solve,
    transition,
)


class TestArena(unittest.TestCase):
    def test_search_labels(self):
        for t, faulty in product(TASKS, (0, 1)):
            world, _ = instance(b"tiny", t, 0)
            rows = graph(world, faulty)
            expected = [-10000] * 6
            for path in product(ACTIONS, repeat=5):
                s = 0
                total = 0
                for a in path:
                    s, r = rows[s].edges[a]
                    total += r
                expected[path[0]] = max(expected[path[0]], total)
            self.assertEqual(tuple(expected), solve(rows)[0])
            self.assertEqual(rows[-1].state, END)
            self.assertEqual(rows[-1].weights, ONES)
            for prior, bias in product((0, 1), repeat=2):
                table = Table(rows, prior, bias)
                for s, row in enumerate(rows):
                    p, v = table.predict(s)
                    self.assertAlmostEqual(sum(p), 1)
                    self.assertTrue(min(p) > 0)
                    self.assertEqual(v * 512, forecast(world, row.state, bias))
                    for a in ACTIONS:
                        r, d, nxt = table.step(s, a, None)
                        self.assertEqual(d, 1)
                        if s + 1 == len(rows):
                            self.assertEqual((nxt, r, v), (s, 0, 0))
                        else:
                            self.assertGreater(nxt, s)

    def test_wind_and_lamp(self):
        w, _ = instance(b"example", "Aim", 0)
        w = w._replace(fault=1, order=tuple(ACTIONS), target=(0,) * 5, weight=(5,) * 5)
        self.assertEqual(transition(w, (0, 0, 0), 3, 0), ((1, 2, 2), -11))
        self.assertEqual(transition(w, (0, 0, 0), 3, 1), ((1, 1, 1), -6))
        w, _ = instance(b"example", "Lights", 0)
        w = w._replace(fault=0, order=tuple(ACTIONS), target=(0,), weight=(40,) * 6)
        self.assertEqual(transition(w, (0, 0, 0), 0, 0), ((1, 35, 0), 0))
        self.assertEqual(transition(w, (0, 0, 0), 0, 1), ((1, 33, 0), 0))
        self.assertEqual(transition(w, (4, 0, 0), 0, 0), (END, -80))

    def test_work(self):
        w, seed = instance(b"test", "Aim", 1)
        rows = graph(w, 1)
        table = Table(rows, 1, 0)
        for budget in BUDGETS:
            for m in python_methods(budget):
                with self.subTest(m=m, b=budget):
                    x = run_python(table, rows, m, budget, seed)
                    x.validate(budget, len(rows))
                    with self.assertRaises(ValueError):
                        x._replace(steps=x.steps + 1).validate(budget, len(rows))
                    self.assertEqual(signature(x), signature(x._replace(ns=123)))

    def test_comparisons(self):
        self.assertAlmostEqual(critical(48), 2.81295221259, places=9)
        x = Decision("x", 0, 0, 1, 1, 0, 0.0, 0, 0)
        y = x._replace(method="y", action=1)
        rows = [
            Case(t, i, (0, 0, f), 70, (3, 0), (2, 0), {"x": x, "y": y})
            for i, t, f in product(range(48), TASKS, (0, 1))
        ]
        self.assertEqual(primary(rows, "x", "y")[-1], 1)
        self.assertEqual(primary(rows, "y", "x")[-1], 0)
        rows[0] = rows[0]._replace(q=(0, 26))
        rows[1] = rows[1]._replace(q=(0, 26))
        c = compare(rows, "x", "y")
        self.assertEqual(c[:2], (48, 192))
        self.assertEqual(c[8:11], (0, 2, 1))
        self.assertEqual(primary(rows, "x", "y")[-1], 0)

    def test_bad_salt(self):
        with self.assertRaises(ValueError):
            checked("validation", "ab")
        self.assertEqual(
            len(set(json.loads((HERE / "commitments.json").read_bytes()).values())), 4
        )


if __name__ == "__main__":
    unittest.main()
