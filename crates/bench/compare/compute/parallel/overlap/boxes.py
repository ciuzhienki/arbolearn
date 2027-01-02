"""A deterministic bound on the four All gains against Mirror. See boxes.md."""

from bisect import bisect_left
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, pairwise, product
from math import factorial, prod
from typing import NamedTuple

from geometry import COSTS, DEN, VALUE, D, Q, truth
from mirror import ceiling

ASSIGN = tuple(
    (i, j, *(k for k in range(4) if k not in (i, j)))
    for i, j in combinations(range(4), 2)
)


class Box(NamedTuple):
    first: tuple[bool, bool]
    mass: tuple[int, int]
    ends: tuple[tuple[int, int], tuple[int, int]]
    payoff: tuple[int, int]


def median(tilt):
    """Find the bin containing rank D/2 under this signed tilt."""

    def prefix(index):
        return index * (4 * Q + tilt * (index - Q))

    k = bisect_left(range(Q + 1), D // 2, key=prefix)
    if not prefix(k - 1) < D // 2 < prefix(k):
        raise ArithmeticError("expected one split bin")
    return k - 1


def boxes(tilt, edge):
    a, b = median(tilt), median(-tilt)
    gate = Q // 2 + (28 if edge else -1) * (Q // 64)
    cuts = sorted({*range(0, Q + 1, Q // 8), a, a + 1, b, b + 1, gate, gate + Q // 32})
    for start, stop in pairwise(cuts):
        if start in (a, b):
            continue
        hit = int(gate <= start < gate + Q // 32)
        u, v = 2 * start + 1 - Q, 2 * stop - 1 - Q

        def payoff(q, hit=hit):
            return -2 * VALUE * hit - sum(
                max(0, abs(q - Q // 2) - i * (Q // 32)) for i in range(1, 25)
            )

        def density(q):
            return 4 * Q + tilt * q, 4 * Q - tilt * q

        totals = tuple((stop - start) * n for n in density(start + stop - Q))
        yield Box(
            (start < a, start < b),
            totals,
            (density(u), density(v)),
            tuple(sorted((payoff(u), payoff(v)))),
        )


def posterior(columns, orders):
    """Compute unnormalized coefficients and total weight for A subsets."""
    weights = [0] * 4
    total = 0
    for i, j, k, h in orders:
        weight = columns[i][0] * columns[j][0] * columns[k][1] * columns[h][1]
        total += weight
        weights[i] += weight
        weights[j] += weight
    return [2 * w - total for w in weights], total


def extrema(records, orders):
    """Outermost score ratios in units of 1/(2 VALUE)."""
    low = high = None
    for columns in product(*(r.ends for r in records)):
        coeffs, mass = posterior(columns, orders)
        if mass <= 0 or sum(coeffs):
            raise ArithmeticError("invalid corner weights")
        left = sum(c * r.payoff[c < 0] for c, r in zip(coeffs, records))
        right = sum(c * r.payoff[c > 0] for c, r in zip(coeffs, records))
        if low is None or left * low[1] < low[0] * mass:
            low = left, mass
        if high is None or right * high[1] > high[0] * mass:
            high = right, mass
    return low, high


def lower(tilt, edge, strata):
    """Regret from boxes certified to make a strict error, averaged over prices."""
    model = truth(1, tilt, edge)
    loss = 0
    for group in combinations_with_replacement(boxes(tilt, edge), 4):
        orders = ASSIGN
        if strata:
            orders = [
                (i, j, k, h)
                for i, j, k, h in ASSIGN
                if group[i].first[0] != group[j].first[0]
                and group[k].first[1] != group[h].first[1]
            ]
            if not orders:
                continue
        _, mass = posterior([r.mass for r in group], orders)
        repeat = prod(factorial(n) for n in Counter(group).values())
        weight, rem = divmod(mass * (1 if strata else 4), repeat)
        if rem:
            raise ArithmeticError("nonintegral box weight")
        (lo, p), (hi, q) = extrema(group, orders)
        for c in COSTS:
            margin = model.margin(c)
            cut = c * (VALUE // 4)
            if (margin > 0 and hi < cut * q) or (margin < 0 and lo > cut * p):
                loss += abs(margin) * weight
    return F(loss, len(COSTS) * DEN * (D // 2 if strata else D) ** 4)


def bounds():
    """Return lower bounds on regret and upper bounds on expected net gain."""
    baseline = ceiling()[0]
    for name, strata in (("I/G", False), ("S/SG", True)):
        # The other half of all inputs has nonnegative loss.
        minimum = (
            sum(lower(t, g, strata) for t, g in product((2, 3), (False, True))) / 8
        )
        yield name, minimum, baseline - minimum


if __name__ == "__main__":
    for name, loss, gain in bounds():
        print(
            name, "regret >=", loss, "gain <=", gain, "below target", gain < F(1, 200)
        )
