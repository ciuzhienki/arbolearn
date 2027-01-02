"""Check the adapters with ordered histories and the sibling CPU recursion."""

import sys
import unittest
from decimal import Decimal
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path

from chance import (
    BANK,
    BUDGETS,
    HALF,
    RATES,
    SIZES,
    adapter,
    continuation,
    deploy,
    forecast,
    inspect,
    score,
    signal_table,
    weighted,
    witness,
)
from review import display

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recursive"))
from rmcts import batched, posterior, recursive


class Contracts(unittest.TestCase):
    def test_cached_edges(self):
        for search in (recursive, batched):
            for n in BUDGETS:
                for payoff in (F(1, 128), -F(127, 128)):
                    branch = {0: 0, 1: payoff}
                    steps = []

                    def step(state, a, branch=branch, steps=steps):
                        steps.append(a)
                        return branch[a]

                    (root,), work = search(
                        [None],
                        2 * n + 1,
                        1,
                        step=step,
                        describe=lambda s: (1, s, (0, 1) if s is None else ()),
                        infer=lambda rows: [((1, 1), 0) for _ in rows],
                        offset=lambda *_: F(3, 8),
                    )
                    self.assertEqual(steps, [0, 1])
                    self.assertEqual(root.counts, (n, n))
                    self.assertEqual(root.action, int(payoff > 0))
                    self.assertEqual(
                        (work.rows, work.edges, work.terminal_credits), (1, 2, 2 * n)
                    )

    def test_ordered_histories(self):
        g = F(1, 16)
        for p in (g / 2, 2 * g):
            for method in ("Cache", "Redraw", "Covered", "Complete", "Pair"):
                table = forecast(g, p) if method in ("Covered", "Complete") else None
                plan = adapter(method, g, 8, table)
                q = choice = F(0)
                for sequence in product((0, 1), repeat=plan.draws):
                    probability = prod(p if x else 1 - p for x in sequence)
                    if method == "Pair":
                        choice += (
                            probability * (not any(sequence)) / (1 + (1 - 2 * g) ** 8)
                        )
                        continue
                    if method == "Complete" or (
                        method == "Covered" and len(set(sequence)) == 2
                    ):
                        value = g - p
                    else:
                        value = sum(g - x for x in sequence) / len(sequence)
                    q += probability * value
                    choice += probability * (value > 0)
                test = score(plan, g, p)
                self.assertEqual(test[0], choice)
                if method != "Pair":
                    self.assertEqual(test[-2], q - g + p)

    def test_indistinguishability(self):
        for g in (F(1, 16), F(1, 128)):
            for n in BUDGETS:
                error, alpha = witness(g, n)
                for clean_choice in (F(0), F(1), HALF, alpha):
                    self.assertGreaterEqual(
                        max(1 - clean_choice, clean_choice * (1 - 2 * g) ** n), error
                    )
                plan = adapter("Pair", g, n)
                self.assertEqual(
                    [score(plan, g, p)[2] for p in (0, 2 * g)], [g * error] * 2
                )

    def test_no_peeking(self):
        for r in RATES:
            table = signal_table(r)
            legal = [
                sum(w for s, h, w in table if guesses[s] == h)
                for guesses in product((0, 1), repeat=2)
            ]
            self.assertEqual(max(legal), r)
            self.assertEqual(inspect(table, 0, False).value, max(legal))
            self.assertEqual(inspect(table, 0, True).value, 1)
            self.assertEqual(deploy(True, r)[0], max(legal))
            self.assertEqual(deploy(False, r)[0], BANK)
            for private in (True, False):
                plan = inspect(table, 8, private)
                self.assertEqual(plan.enter is None, r < 1)

    def test_posterior(self):
        for rate in RATES:
            for n in SIZES:
                for private in (False, True):
                    plan = inspect(signal_table(rate), n, private)
                    if plan.value is None:
                        continue
                    k = n // plan.groups
                    scores = (1, 0) if private else (rate, 1 - rate)
                    policy = posterior(scores, (1, 1), k - 1, 1)
                    v = (
                        0.5
                        + (k - 1)
                        * sum(p * x for p, x in zip(policy, scores, strict=True))
                    ) / k
                    self.assertAlmostEqual(v, plan.value, places=12)
                    self.assertEqual(plan.enter, int(v > BANK))
                    self.assertEqual(plan.terminals, 1 + 2 * len(signal_table(rate)))

    def test_rare_display(self):
        self.assertGreater(Decimal(display(F(1, 256) ** 512)), 0)

    def test_missing_or_invalid_input(self):
        with self.assertRaises(ValueError):
            adapter("Complete", F(1, 16), 8)
        with self.assertRaises(ValueError):
            adapter("Cache", F(1, 16), 8, forecast(F(1, 16), HALF))
        with self.assertRaises(ValueError):
            weighted(forecast(F(1, 16), F(0)), False, True)
        with self.assertRaises(ValueError):
            continuation(HALF, 2)


if __name__ == "__main__":
    unittest.main()
