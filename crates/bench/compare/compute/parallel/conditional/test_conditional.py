"""Cross-check the graph, the moment bound, the correction, and the scores."""

import math
import unittest
from decimal import Decimal as D
from decimal import localcontext
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations, product
from pathlib import Path

from compare import (
    CASES,
    PENALTIES,
    SAFE,
    decisions,
    estimates,
    lower_bound,
    raw,
    score,
)
from conditional import binary, corrected, fold, matching, powers


def graph(groups, t):
    """Expand the rows into a graph with a shared zero leaf."""
    spec = spec_from_file_location(
        "factor", Path(__file__).resolve().parents[1] / "factor" / "reference.py"
    )
    reference = module_from_spec(spec)
    spec.loader.exec_module(reference)
    leaf = len(groups) + 1
    states = [(0, 0, float(t), 2)]
    actions = [(1, 1), (1, leaf)]
    outcomes = [(1, float(SAFE), 0, leaf)]
    for index, (mass, _, _) in enumerate(groups, start=1):
        outcomes.append((mass, 0, 1, index))
    for _, k, n in groups:
        outcomes.append((1, 0, 0, leaf))
        actions.append((1, len(outcomes)))
        outcomes.extend([(1, 1, 0, leaf)] * k + [(1, -1, 0, leaf)] * (n - k))
        actions.append((1, len(outcomes)))
        states.append((0, 0, float(t), len(actions)))
    states.append((0, 1, 1, len(actions)))
    return reference.solve(
        {
            "levels": [0, 1, leaf, leaf + 1],
            "states": states,
            "actions": actions,
            "outcomes": outcomes,
        },
        "reverse",
    )


def average(n, mu, t):
    total = D(0)
    for signs in product((-1, 1), repeat=n):
        probability = math.prod((1 + y * mu) / 2 for y in signs)
        total += probability * corrected(signs.count(1), n, t)[0]
    return total


def ordered(first, second, n, penalty, name):
    """Evaluate all ordered signs independently in binary64 at n = 2 or 3."""
    t = float(penalty)

    def value(gap):
        return (gap + math.hypot(t, gap) - t) / 2

    def estimate(signs):
        y = sum(signs)
        if name == "Jackknife":
            return n * value(y / n) - (n - 1) / n * sum(
                value((y - x) / (n - 1)) for x in signs
            )
        if name == "Paired":
            d = math.hypot(t, 1) - t
            return (y / n + d * (y * y - n) / (n * (n - 1))) / 2 + d**3 / 16
        return value(y / (n + 2 * float(name)))

    def policy(entry):
        gap = entry - 0.125
        if abs(gap) < 1e-14:
            return 0.5
        return value(gap) / gap

    truth = (value(first / 4 - 1) + value(second / 4 - 1)) / 2
    gap = abs(truth - 0.125)
    records = []
    chances = [first / 8] * n + [second / 8] * n
    for signs in product((-1, 1), repeat=2 * n):
        p = math.prod(q if y > 0 else 1 - q for q, y in zip(chances, signs))
        if p:
            entry = (estimate(signs[:n]) + estimate(signs[n:])) / 2
            wrong = (entry > 0.125 + 1e-14) != (truth > 0.125 + 1e-14)
            records.append(
                (p, entry - truth, abs(policy(entry) - policy(truth)), wrong)
            )
    bias = math.fsum(p * e for p, e, _, _ in records)
    var = math.fsum(p * (e - bias) ** 2 for p, e, _, _ in records)
    mse = var + bias**2
    mae = math.fsum(p * e for p, _, e, _ in records)
    error = math.fsum(p for p, _, _, wrong in records if wrong)
    return (
        bias,
        var,
        mse,
        math.sqrt(mse),
        mae,
        error,
        error * gap,
        error if gap >= 0.125 - 1e-14 else 0,
        gap if error else 0,
    )


class TestConditional(unittest.TestCase):
    def setUp(self):
        self.enterContext(localcontext()).prec = 70

    def test_grouped_graph(self):
        groups = [(2, 0, 2), (4, 1, 3), (1, 5, 5), (3, 1, 2)]
        for t in PENALTIES:
            children, entry, root = fold(groups, SAFE, t)
            ref = graph(groups, t)
            self.assertAlmostEqual(float(entry), ref["q"][1], delta=1e-12)
            for i, (v, p) in enumerate([root, *children]):
                self.assertAlmostEqual(float(v), ref["values"][i], delta=1e-12)
                self.assertAlmostEqual(float(p), ref["policy"][2 * i + 1], delta=1e-12)
            duplicated = [(w, 2 * k, 2 * n) for w, k, n in groups]
            self.assertEqual(fold(duplicated, SAFE, t), (children, entry, root))

    def test_grouping_matters(self):
        a = fold([(1, 0, 2), (1, 2, 2)], SAFE, D(1))
        b = fold([(1, 1, 2), (1, 1, 2)], SAFE, D(1))
        self.assertGreater(a[1], SAFE)
        self.assertLess(b[1], SAFE)
        self.assertGreater(math.log((1 + math.cosh(1)) / 2), float(SAFE))
        self.assertGreater(math.tanh(0.5) / 2, float(SAFE))

    def test_same_observations(self):
        for t in PENALTIES:
            laws = matching(t)
            for signs in product((-1, 1), repeat=3):
                masses = [
                    sum(p * math.prod((1 + y * mu) / 2 for y in signs) for p, mu in law)
                    for law in laws
                ]
                self.assertLess(abs(masses[0] - masses[1]), D("1e-60"))
            a, b = [sum(p * raw(mu, t) for p, mu in law) for law in laws]
            for n in (2, 3):
                bound = corrected(0, n, t)[1]
                self.assertLess(abs(b - a - 2 * bound), D("1e-60"))
                for law, sign in zip(laws, (1, -1)):
                    for _, mu in law:
                        y = average(n, mu, t)
                        self.assertLess(abs(y - raw(mu, t) - sign * bound), D("1e-60"))
        self.assertGreater(lower_bound(65536, D(1))[1], 0)

    def test_pairings(self):
        for n in range(2, 7):
            for k in range(n + 1):
                signs = [1] * k + [-1] * (n - k)
                for j, w in enumerate(powers(k, n), start=1):
                    products = [
                        math.prod(1 - a * b for a, b in zip(row[::2], row[1::2]))
                        for row in permutations(signs, 2 * j)
                    ]
                    self.assertLess(
                        abs(w - D(sum(products)) / len(products)), D("1e-60")
                    )

    def test_ordered_moments_and_bias(self):
        for t, n in product(PENALTIES, (2, 3, 4, 6, 8)):
            for i in range(-8, 9):
                mu = D(i) / 8
                expected = average(n, mu, t)
                self.assertLessEqual(
                    abs(expected - raw(mu, t)), corrected(0, n, t)[1] + D("1e-60")
                )

    def test_copies_and_missing_outcomes(self):
        bound = corrected(0, 2, D(1))[1]
        clone = (corrected(0, 2, D(1))[0] + corrected(2, 2, D(1))[0]) / 2
        self.assertGreater(clone, bound)
        self.assertLess(corrected(1, 2, D(1))[0], 0)
        self.assertEqual(binary(0, D(0), D(1)), (0, D("0.5")))
        for rows in ([], [(0, 1, 2)], [(1, 0, 0)], [(1, 3, 2)]):
            with self.assertRaises(ValueError):
                fold(rows, SAFE, D(1))
        with self.assertRaises(ValueError):
            corrected(1, 1, D(1))
        with self.assertRaises(ValueError):
            binary(0, D(0), D(0))

    def test_attained_bound_and_order(self):
        for t, n in product(PENALTIES, (2, 3, 4, 6, 7, 8, 16, 32)):
            values = estimates(n, t)["Paired"]
            bound = corrected(0, n, t)[1]
            for i in (-1, 0, 1):
                row = score(decisions(values, t), (4 + 4 * i,) * 2, n, t)
                self.assertLess(abs(row.bias - bound), D("1e-60"))
        for t in (D("0.25"), D("0.75"), D(1)):
            d = (1 + t * t).sqrt() - t
            data = estimates(2, t)
            self.assertEqual(data[0][1], 0)
            self.assertLess(abs(data["Jackknife"][1] + d / 2), D("1e-60"))
            values = data["Paired"]
            self.assertLess(abs(values[1] - values[0] + d - D("0.5")), D("1e-60"))

    def test_deterministic_entry(self):
        for t, n in product(PENALTIES, (8, 16, 32)):
            for values in estimates(n, t).values():
                row = score(decisions(values, t), (0, 8), n, t)
                self.assertEqual(row.variance, 0)
                self.assertLess(abs(row.mse - row.bias**2), D("1e-60"))

    def test_every_small_score(self):
        for t, n in product(PENALTIES, (2, 3)):
            for name, values in estimates(n, t).items():
                table = decisions(values, t)
                for law in CASES:
                    expected = ordered(*law, n, t, name)
                    result = score(table, law, n, t)
                    for x, y in zip(expected, result, strict=True):
                        self.assertAlmostEqual(x, float(y), delta=1e-12)


if __name__ == "__main__":
    unittest.main()
