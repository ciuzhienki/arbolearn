"""Exact first-action probabilities under two schedules, two proposals, and two tasks."""

from fractions import Fraction as F
from itertools import product
from math import comb
from typing import NamedTuple

from screen import calls


class Choice(NamedTuple):
    """Probability of choosing the designated two-gate branch."""

    mean: F
    path: F
    graph: F
    certified: F


def probability(k, n):
    return F(comb(n, k) * 5 ** (n - k), 6**n)


def hit(n, systematic):
    """A gate can match at most once under systematic sampling with at most six draws."""
    if type(n) is not int or n < 1 or (systematic and n > 6):
        raise ValueError("require positive trials, at most six for systematic draws")
    return F(n, 6) if systematic else 1 - F(5, 6) ** n


def given_counts(a, b, systematic):
    """Condition on a trials for the main alternative and b for the two gates."""
    if any(type(n) is not int or n not in (2, 3) for n in (a, b)):
        raise ValueError("these schedules give each action two or three trials")
    path = F(b, 36) if systematic else 1 - F(35, 36) ** b
    graph = hit(b, systematic) ** 2
    # To beat -30 with misses costing 40, over 5/4 of the trial count must score hits.
    mean = (
        F(0)
        if systematic
        else sum(probability(k, 2 * b) for k in range(2 * b + 1) if 4 * k > 5 * b)
    )
    gate = Choice(mean, path, graph, graph)

    # The tempting branch beats -55 on average only if every draw matches.
    missed = 1 - hit(a, systematic)
    error = F(0) if systematic else missed * probability(2 * b, 2 * b)
    trap = Choice(error, missed * path, missed * graph, error)
    return gate, trap


def probabilities(lanes, systematic):
    if calls(lanes) != (70, 71):
        raise ValueError("unmatched work")
    extra = lanes - 12
    totals = [[F(0)] * 4 for _ in range(2)]
    for i, j in product(range(2), repeat=2):
        weight = F(comb(4, extra - i - j), comb(6, extra))
        for row, outcomes in zip(
            totals, given_counts(2 + i, 2 + j, systematic), strict=True
        ):
            for k, x in enumerate(outcomes):
                row[k] += weight * x
    return tuple(Choice(*row) for row in totals)


if __name__ == "__main__":
    print("lanes systematic task", *Choice._fields)
    for n, cover in product((14, 16), (False, True)):
        gate, trap = probabilities(n, cover)
        print(n, cover, "Gate", *gate)
        print(n, cover, "Trap", *trap)
