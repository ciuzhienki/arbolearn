"""Independent backward check of the three closest methods at the sole signal."""

# usage: python3 -BS verify.py

import argparse
import csv
from decimal import Decimal as D
from decimal import localcontext
from functools import lru_cache
from pathlib import Path

BUDGET = 32
EPS = D(2) ** -44


def solve(a, b, prior, penalty=D("0.5")):
    # Solve the quadratic equation for the first probability directly.
    d = a - b
    p = prior
    if d:
        delta = penalty - d
        p = ((delta**2 + 4 * d * prior * penalty).sqrt() - delta) / (2 * d)
    q = 1 - p
    sensitivity = p * p * (1 - prior) / (p * p * (1 - prior) + q * q * prior)
    return p * a + q * b, p, sensitivity


def verify(prior, pairs):
    @lru_cache(None)
    def decision(n, m, i, j):
        _, p, w = solve(D(i) / n, D(j) / m, prior)

        def deficits(prob):
            return (n + m + 1) * (2 * prob - 1) + m - n

        def score(prob):
            return prob**2 / (n * (n + 1)) - (1 - prob) ** 2 / (m * (m + 1))

        # Direct marginal and deficit comparisons. A gap from zero guards rounded ties.
        def sign(x):
            if abs(x) < D("1e-30"):
                return 0
            if abs(x) <= EPS * 128:
                raise ArithmeticError("inspect a nearly tied decision")
            return 1 if x > 0 else -1

        return tuple(map(sign, (score(w), score(p), deficits(p))))

    @lru_cache(None)
    def final(n, i, j):
        return solve(D(i) / n, D(j) / (BUDGET - n), prior)[0]

    for name, (a, b) in pairs.items():
        goal = solve(D(a) / 16, D(b) / 16, prior)[0]
        costs = {}
        for k in range(BUDGET, 1, -1):
            update = {}
            for n in range(1, k):
                for i in range(n + 1):
                    for j in range(k - n + 1):
                        if k == BUDGET:
                            result = ((final(n, i, j) - goal) ** 2,) * 6
                        else:
                            # Three methods with both fixed physical orders.
                            slots = decision(n, k - n, i, j)
                            left, right = costs[n + 1, i, j], costs[n, i, j]
                            win_left, win_right = (
                                costs[n + 1, i + 1, j],
                                costs[n, i, j + 1],
                            )
                            result = tuple(
                                ((16 - a) * left[z] + a * win_left[z]) / 16
                                if slots[z // 2] > 0 or (slots[z // 2] == 0 and z % 2)
                                else ((16 - b) * right[z] + b * win_right[z]) / 16
                                for z in range(6)
                            )
                        update[n, i, j] = result
            costs = update

        def combine(method, a=a, b=b, costs=costs):
            return (
                sum(
                    (a if i else 16 - a)
                    * (b if j else 16 - b)
                    * (v[2 * method] + v[2 * method + 1])
                    for (_, i, j), v in costs.items()
                )
                / 512
            )

        yield name, tuple(map(combine, range(3)))


def adverse():
    """Certify the event in Low where the better action receives no second draw."""
    for n in range(1, 15):
        # A lower bound on the inferior action's empirical lead on this event.
        gap = D(0) if n < 10 else D(1) / n
        _, _, w = solve(gap, D(0), D(7) / 8, D(1) / 8)
        if w * w / (n * (n + 1)) <= (1 - w) ** 2 / 2:
            raise ArithmeticError("second action could be drawn again")
    return D(7) / 16 * (1 - (D(15) / 16) ** 10)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    source = Path(__file__).with_name("cases.tsv")
    with source.open() as f:
        rows = {
            (D(r["prior"]), r["case"]): r
            for r in csv.DictReader(f, delimiter="\t")
            if D(r["penalty"]) == D("0.5") and int(r["budget"]) == BUDGET
        }
    cases = {
        "Wide": (4, 12),
        "Close": (7, 9),
        "Low": (1, 9),
        "High": (7, 15),
        "Tie": (8, 8),
    }
    names = ("slope", "mass", "posterior")
    totals = [D(0)] * 3
    with localcontext() as ctx:
        ctx.prec = 40
        print("Low event probability", format(adverse(), ".15g"))
        for prior in (D(1) / 8, D(1) / 2, D(7) / 8):
            for name, errors in verify(prior, cases):
                for i, (rule, error) in enumerate(zip(names, errors, strict=True)):
                    stored = D(rows[prior, name][rule + "_mse"])
                    if abs(stored - error) > D("5.1e-14"):
                        raise ValueError((prior, name, rule, error, stored))
                    totals[i] += error
        for rule, total in zip(names, totals, strict=True):
            print(rule, format(total / 15, ".15g"))


if __name__ == "__main__":
    main()
