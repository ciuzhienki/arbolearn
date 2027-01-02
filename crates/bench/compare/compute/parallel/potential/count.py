"""Sum the exact law of the two Route batches using inclusion and exclusion."""

# usage: python3 -BS crates/bench/compare/compute/parallel/potential/count.py

import sys
from fractions import Fraction as F
from itertools import product
from math import comb
from typing import NamedTuple

WEIGHTS = (F(1, 4), F(1), F(4))
SAFE = F(7, 10)


class Kind(NamedTuple):
    width: int
    drawn_a: int
    live_a: int
    live_b: int


class Summary(NamedTuple):
    hit: F
    regret: F
    omitted: F
    lost: F
    missed_alive: F
    live: F
    ess: F


def _onto(n, weight, a, b):
    """Weight of all length n parent lists using every one of a + b distinct labels."""
    return sum(
        (-1) ** (a + b - i - j) * comb(a, i) * comb(b, j) * (i * weight + j) ** n
        for i, j in product(range(a + 1), range(b + 1))
    )


def law(n, weight, *, select):
    """Each initial label draws A or B uniformly. Each A label has relative mass weight."""
    result = {}
    for k in range(n + 1):
        opening = F(comb(n, k), 2**n)
        if not select:
            result[Kind(n, k, k, n - k)] = opening
            continue
        total = (k * weight + n - k) ** n
        for a, b in product(range(k + 1), range(n - k + 1)):
            choices = comb(k, a) * comb(n - k, b)
            p = opening * choices * _onto(n, weight, a, b) / total
            if p < 0:
                raise ArithmeticError("negative occupancy probability")
            if p:
                result[Kind(n, k, a, b)] = p
    if sum(result.values()) != 1:
        raise ArithmeticError("occupation probabilities do not sum to one")
    return result


def score(group, *, direct=False):
    """One inner policy value in reward units, including stale A identifiers."""
    n, k, a, _ = group
    if direct:
        return F(6 * k, n)
    if not k:
        return F(0)
    q = F(6 * a, 5 * k)
    if k == n:
        return q
    exponent = 10 * q
    if exponent.denominator != 1:
        raise ArithmeticError("nonintegral exponent in registered case")
    odds = 2 ** int(exponent)
    return q * odds / (odds + 1)


def size(group, weight):
    n, k, _, _ = group
    return (k * weight + n - k) ** 2 / (k * weight**2 + n - k)


def summary(weight, *, select=True, direct=False):
    """Separate a missing A proposal, its later extinction, and an incorrect readout."""
    batches = [law(n, weight, select=select) for n in (2, 4)]
    hit = missing = lost = wrong = live = ess = F(0)
    for (i, p), (j, q) in product(*(b.items() for b in batches)):
        mass = p * q
        value = (score(i, direct=direct) + 2 * score(j, direct=direct)) / 3
        if value == SAFE:
            raise ArithmeticError("unexpected tie")
        if not (i.drawn_a or j.drawn_a):
            missing += mass
        elif not (i.live_a or j.live_a):
            lost += mass
        elif value < SAFE:
            wrong += mass
        if value > SAFE:
            hit += mass
        live += mass * (i.live_a + i.live_b + j.live_a + j.live_b) / 6
        ess += mass * (size(i, weight) + size(j, weight)) / 6
    if hit + missing + lost + wrong != 1:
        raise ArithmeticError("outcome decomposition failed")
    return Summary(hit, (1 - hit) * (6 - SAFE), missing, lost, wrong, live, ess)


def matrix():
    for select in (True, False):
        for weight in WEIGHTS:
            yield "select" if select else "keep", weight, summary(weight, select=select)
    yield "direct", F(1), summary(F(1), select=False, direct=True)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit(
            "usage: python3 -BS crates/bench/compare/compute/parallel/potential/count.py"
        )
    print("parents", "weight", *Summary._fields, sep="\t")
    for mode, w, row in matrix():
        print(mode, w, *row, sep="\t")
