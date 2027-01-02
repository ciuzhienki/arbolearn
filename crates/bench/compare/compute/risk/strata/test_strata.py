"""Direct permutation enumeration and small checks without measurements or training."""

import random
import unittest
from collections import Counter
from fractions import Fraction as F
from itertools import pairwise, permutations, product

from integrate import evaluate, law
from review import paid
from skills import BUDGETS, CASES, METHODS, Q, choose, play, simulator, windows


def direct(name, q, n):
    """Enumerate labelled strata and intervals. Do not use occupancy recurrences."""
    options = []
    for pair in windows(name, q):
        if all(left == right for left, right in pair):
            options.append([((0,) * n, 1)])
            continue
        cuts = sorted({*range(0, Q + 1, Q // n), *pair[0], *pair[1]})
        groups = [[] for _ in range(n)]
        for a, b in pairwise(cuts):
            groups[a * n // Q].append((a, b - a))
        columns = []
        for jitter in product(*groups):
            mass = 1
            for _, w in jitter:
                mass *= w
            for v in permutations(i for i, _ in jitter):
                columns.append((v, mass))
        options.append(columns)
    outcomes = Counter()
    release = simulator(name, q)
    for trial in product(*options):
        weight = 1
        for _, count in trial:
            weight *= count
        rows = list(zip(*(v for v, _ in trial), strict=True))
        hits = tuple(sum(release(a, x) for x in rows) for a in range(2))
        outcomes[hits] += weight
    return {k: F(v, sum(outcomes.values())) for k, v in outcomes.items()}


class TestStrata(unittest.TestCase):
    def test_labelled(self):
        for name, q, n in (
            ("Cross", 850, 3),
            ("Late", 216, 2),
            ("Mirror", 216, 2),
            ("Gate", 1128, 3),
        ):
            exact = direct(name, q, n)
            _, _, coupled = law(name, q, "Joint", n, n)
            self.assertEqual(
                exact, {k: F(v, sum(coupled.values())) for k, v in coupled.items()}
            )
            _, _, independent = law(name, q, "Latin", n, n)
            for k, v in independent.items():
                p = F(1)
                for j in range(2):
                    p *= sum(w for x, w in exact.items() if x[j] == k[j])
                self.assertEqual(F(v, sum(independent.values())), p)

    def test_sign_reversal(self):
        release = simulator("Cross", 1200)
        self.assertEqual(release(1, [0, Q - 1]), 1)
        self.assertEqual(release(1, [0, 0]), 0)
        with self.assertRaises(ValueError):
            release(1, [0])

    def test_margins(self):
        self.assertEqual(choose(25, 4, 4, 0, 1), 1)
        self.assertEqual(evaluate("Rare", 24, "Latin", 8, 4)[2], F(1, 25))
        self.assertEqual(evaluate("Cross", 1200, "Latin", 8, 4)[2], F(1, 6))
        for m in METHODS:
            a, b, _ = law("Trail", 10, m, 4, 4)
            for risk, width in ((a, 4), (b, 10)):
                survival = F(1)
                for j in range(1, 9):
                    survival *= (1 - F(j * width, Q)) ** 2
                self.assertEqual(risk, 1 - survival)

    def test_ledger(self):
        class Counted(random.Random):
            draws = swaps = shuffles = 0

            def randrange(self, *args):
                self.draws += 1
                return super().randrange(*args)

            def shuffle(self, x):
                self.shuffles += 1
                self.swaps += len(x) - 1
                super().shuffle(x)

        t = CASES["Trail"].ticks
        for m, n in product(METHODS, BUDGETS):
            g = n // 2 if m == "Joint" else n // 4
            observed = [[], []]

            def release(a, path, observed=observed):
                observed[a].append(path)
                return int(a == 1)

            rng = Counted(800)
            skill, fail, reward = play("Trail", m, g, n - g, release, rng)
            self.assertEqual((skill, fail, reward), (0, 0, -t - 10))
            self.assertEqual(len(observed[skill].pop()), t)
            self.assertEqual(tuple(map(len, observed)), (g, n - g))
            bill = paid(m, n, g, t)
            self.assertEqual(
                (
                    sum(len(x) for group in observed for x in group),
                    rng.draws - t,
                    rng.shuffles,
                    rng.swaps,
                ),
                bill,
            )
            if m in ("Common", "Joint"):
                self.assertEqual(observed[0], observed[1][:g])
            if m in ("Latin", "Joint"):
                for group in observed:
                    for col in zip(*group, strict=True):
                        self.assertEqual(
                            sorted(i * len(group) // Q for i in col),
                            list(range(len(group))),
                        )


if __name__ == "__main__":
    unittest.main()
