"""Check labeled ancestry and complete payments without random draws."""

import hashlib
import unittest
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod
from pathlib import Path

from screen import (
    BUDGETS,
    CANDIDATES,
    METHODS,
    TASKS,
    compare,
    law,
    reference,
    retained,
    score,
    variance_change,
)


def labeled(routes, global_pool):
    """Four named parents and four named children. All settlement coins use eighths."""
    result = defaultdict(int)
    occupied = 0
    parents = [range(4)] * 4 if global_pool else [range(2)] * 2 + [range(2, 4)] * 2
    for a, b in product((0, 1), repeat=2):
        weights = [2, 2, 3 - 2 * a, 3 - 2 * b]
        totals = (
            [sum(weights)] * 4
            if global_pool
            else [4, 4, sum(weights[2:]), sum(weights[2:])]
        )
        pays = [((4, 4), (6, 4))] * 2
        for route in (a, b):
            success = routes[route]
            pays.append(((0, 8 - success), (8, success)))
        for ancestors in product(*parents):
            prob = Q(prod(weights[i] for i in ancestors), 4 * prod(totals))
            occupied += prob * len(set(ancestors)) / 4
            for outcomes in product(*(pays[i] for i in ancestors)):
                values = [[], []]
                numerator = 1
                for i, (v, weight) in zip(ancestors, outcomes, strict=True):
                    values[int(i >= 2)].append(v)
                    numerator *= weight
                if numerator:
                    pair = tuple(
                        Q(sum(cell), len(cell)) if cell else None for cell in values
                    )
                    result[pair] += prob * Q(numerator, 8**4)
    return dict(result), occupied


def deploy(routes, outcomes):
    earned = failed = 0
    for (s, e), mass in outcomes.items():
        # Compare the untransformed running averages before a fresh action and payout.
        standard = Q(s + 8, 3) if s is not None else 4
        express = Q(e + 8, 3) if e is not None else 4
        decisions = (0, 1) if standard == express else (int(standard < express),)
        for action in decisions:
            if action == 0:
                payments = ((4, 16), (6, 16))
            else:
                a, b = routes
                payments = ((0, 3 * (8 - a)), (8, 3 * a), (0, 8 - b), (8, b))
            for value, weight in payments:
                p = mass * Q(weight, len(decisions) * 32)
                earned += p * value
                failed += p * (value == 0)
    return earned, failed


class Particles(unittest.TestCase):
    def test_prior_plan(self):
        plan = Path(__file__).with_name("protocol.md")
        self.assertEqual(
            hashlib.sha256(plan.read_bytes()).hexdigest(),
            "cd6aa68d589e3029cce7b15f27d8dd040441f614d6ff4752e7d8a78ad542fb8f",
        )

    def test_naming_all_four_parents(self):
        for task, method, routes in (
            ("Weather", "Global", (7, 3)),
            ("Strain", "Local", (5, 1)),
        ):
            distribution, ancestors = labeled(routes, method == "Global")
            self.assertEqual(sum(distribution.values()), 1)
            self.assertEqual(distribution, law(task, method, 2))
            self.assertEqual(ancestors, retained(2, method))
            r = score(task, method, 2)
            self.assertEqual(deploy(routes, distribution), (r.reward, r.failure))

    def test_identical_target_laws(self):
        for n in BUDGETS:
            self.assertEqual(
                score("Routing", "Direct", n), score("Weather", "Direct", n)
            )
            for task in TASKS:
                for method in ("Direct", "Stratified"):
                    r = score(task, method, n)
                    self.assertEqual(
                        (r.missing, r.bias_standard, r.bias_express), (0, 0, 0)
                    )
        self.assertEqual(score("Routing", "Local", 2).bias_express, -1)
        self.assertEqual(score("Weather", "Local", 2).bias_express, Q(-1, 2))

    def test_what_happens_after_translation(self):
        for n, task, method in product(BUDGETS, TASKS, METHODS):
            base = score(task, method, n)
            for offset in (-10, 10):
                aligned = score(task, method, n, offset, 4 + offset)
                self.assertEqual(aligned, base._replace(reward=base.reward + offset))
                stagnant = score(task, method, n, offset)
                self.assertLessEqual(
                    abs(stagnant.choose_express - base.choose_express), base.missing
                )
        self.assertNotEqual(
            score("Weather", "Global", 2).choose_express,
            score("Weather", "Global", 2, -10).choose_express,
        )

    def test_estimator_and_decision(self):
        for n in BUDGETS:
            self.assertEqual(reference(n), "Stratified")
            for method in CANDIDATES:
                self.assertFalse(compare(method, n)[-1])
            for task, expected in zip(TASKS, (192, 36, -28), strict=True):
                keep, local = (score(task, m, n) for m in ("Keep", "Local"))
                self.assertEqual(local.bias_express, keep.bias_express)
                self.assertEqual(
                    variance_change(task, n), (expected, local.gap_mse - keep.gap_mse)
                )
                self.assertEqual(local.reward > keep.reward, task == "Strain")


if __name__ == "__main__":
    unittest.main()
