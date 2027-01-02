"""Independent early-signal example at a common model-call budget."""

# usage: python3 -BS crates/bench/compare/compute/parallel/potential/signal_check.py

import sys
from fractions import Fraction as F
from itertools import product
from math import log, prod

from models import UNIT, close, example, replay, require
from replay import midpoints


def masses(labels, error, normalized):
    # The first step favors A by four. At the second step A offers opposite scores.
    if not normalized:
        return [F(1)] * len(labels)
    total = F(2) ** error + F(2) ** -error
    return [8 * F(2) ** (error * c) / total if a == 0 else F(1) for a, c in labels]


def hit(labels, weights, select):
    n = len(labels)
    if not select:
        return 1 - F(1, 2) ** sum(a == 0 for a, _ in labels)
    mass = sum(w for (a, _), w in zip(labels, weights, strict=True) if a == 0)
    p = mass / sum(weights)
    return 1 - (1 - p / 2) ** n


def check(model, method, labels, weights, parents, outcomes, select, expected):
    n = len(labels)
    # Safe can pay any of its fees. The proof bounds its score for every fee sequence.
    draws = [0.25, 0.75] * ((5 + int(select)) * n // 2) + [0.25] * (
        (5 + int(select)) * n % 2
    )
    draws.extend(0.25 + a / 2 for a, _ in labels)
    draws.extend(0.5 - c / 4 for _, c in labels)
    draws.extend([0.25] * (2 * n))
    if select:
        draws.extend(midpoints(weights, parents))
    draws.extend(0.25 + a / 2 for a in outcomes)
    result = replay(model, n, draws, method, signal=True, select=select)
    require(result.action == expected, method, labels, parents, outcomes, result.action)
    require(
        result.cost.extra_steps == (10 if method == "normalized" else 0), result.cost
    )
    require(0.03 - 1e-10 <= result.q[0] / UNIT <= 0.05 + 1e-10, result.q)
    before = result.trace[8]
    require(before.parents == parents, before.parents, parents)
    for w, z in zip(weights, before.log_weights, strict=True):
        scale = F(2, 5) if method == "normalized" else F(1)
        close(log(scale * w), z)
    for v in before.estimates:
        close(v, 0)


def ordered(method, error, select):
    """Sum over branch and sign labels, parent lists, and fresh outcomes after selection."""
    model = example(error, signal=True)
    normalized = method == "normalized"
    n = 2 if normalized else 3
    checks = 0
    probability = F(0)
    for labels in product(product((0, 1), (1, -1)), repeat=n):
        weights = masses(labels, error, normalized)
        lists = product(range(n), repeat=n) if select else [tuple(range(n))]
        seen = set()
        total = F(0)
        for parents in lists:
            p = (
                prod(weights[j] for j in parents) / sum(weights) ** n
                if select
                else F(1)
            )
            successes = 0
            for outcomes in product((0, 1), repeat=n):
                win = any(
                    labels[j][0] == 0 and outcome == 0
                    for j, outcome in zip(parents, outcomes, strict=True)
                )
                successes += win
                # Check all normalized cases and both available decisions for each other label list.
                if normalized or win not in seen:
                    check(
                        model, method, labels, weights, parents, outcomes, select, win
                    )
                    seen.add(win)
                    checks += 1
            total += p * F(successes, 2**n)
        require(total == hit(labels, weights, select), labels, total)
        probability += total / 4**n
    if not select:
        require(probability == 1 - F(3, 4) ** n, probability)
    return probability, checks


def matrix():
    for method in ("normalized", "raw", "centered"):
        for error in (0, 2):
            for select in (False, True):
                p, cases = ordered(method, error, select)
                yield method, error, int(select), p, cases


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit(
            "usage: python3 -BS crates/bench/compare/compute/parallel/potential/signal_check.py"
        )
    print("method", "error", "select", "hit", "replays", sep="\t")
    for row in matrix():
        print(*row, sep="\t")
