"""Independent policy improvement on an immutable, finite sample graph."""

from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import pairwise
from math import inf, isfinite, nextafter


def _real(x):
    if type(x) not in (float, int):
        raise ValueError("expected a binary64 number")
    try:
        y = float(x)
    except OverflowError as error:
        raise ValueError("input outside binary64") from error
    if not isfinite(y):
        raise ValueError("expected a finite number")
    return Fraction(y)


def _index(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a nonnegative integer index")
    return x


def _rows(graph, name, size):
    rows = graph[name]
    if type(rows) not in (list, tuple):
        raise ValueError(f"expected an array for {name}")
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != size:
            raise ValueError(f"invalid row in {name}")
        yield (*map(_real, row[:-1]), _index(row[-1]))


def _read(graph):
    if not isinstance(graph, dict) or set(graph) != {
        "levels",
        "states",
        "actions",
        "outcomes",
    }:
        raise ValueError("expected the four graph arrays")
    if type(graph["levels"]) not in (list, tuple):
        raise ValueError("expected an array of level boundaries")
    levels = tuple(map(_index, graph["levels"]))
    states = tuple(_rows(graph, "states", 4))
    actions = tuple(_rows(graph, "actions", 2))
    outcomes = tuple(_rows(graph, "outcomes", 4))
    if (
        len(levels) < 2
        or levels[0]
        or levels[-1] != len(states)
        or any(a >= b for a, b in pairwise(levels))
    ):
        raise ValueError("levels must partition the states into nonempty rows")

    first = 0
    leaves = []
    for _, m, t, stop in states:
        if not 0 <= m <= 1 or t <= 0 or not first <= stop <= len(actions):
            raise ValueError("invalid vote, penalty, or action range")
        leaves.append(stop == first)
        if stop == first and m != 1:
            raise ValueError("a leaf requires a full prediction vote")
        first = stop
    if first != len(actions):
        raise ValueError("unassigned actions")
    first = 0
    for p, stop in actions:
        if p <= 0 or not first < stop <= len(outcomes):
            raise ValueError("invalid prior or empty outcome range")
        first = stop
    if first != len(outcomes):
        raise ValueError("unassigned outcomes")

    # The cumulative action and outcome offsets also delimit each whole level.
    first = 0
    for end in levels[1:]:
        count = states[end - 1][-1]
        stop = actions[count - 1][-1] if count else 0
        for i in range(first, stop):
            w, _, d, j = outcomes[i]
            if w <= 0 or abs(d) > 1 or not end <= j < len(states):
                raise ValueError("invalid mass, discount, or forward link")
            if d == 0 and not leaves[j]:
                raise ValueError("zero discount must point to a leaf")
        first = stop
    return levels, states, actions, outcomes


def _weights(rows):
    total = sum(row[0] for row in rows)
    p = tuple(row[0] / total for row in rows)
    if any(float(x) == 0 for x in p):
        raise ArithmeticError("normalization erased a positive input weight")
    return p


def _decimal(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def _forward(p, gaps):
    with localcontext(Context(prec=80)):
        # Shift the scores first. At least one exponent is zero.
        w = [_decimal(a) * (-_decimal(g)).exp() for a, g in zip(p, gaps)]
        total = sum(w)
        return [float(x / total) for x in w]


def _reverse(p, gaps):
    # Solve sum p_i / (z + gap_i) = 1. Compare masses as exact rationals.
    def residual(z):
        return sum(a / (z + g) for a, g in zip(p, gaps)) - 1

    def dyadic(k):
        return Fraction(1, 1 << k)

    # Bracket the positive root within a factor of two, even for a tiny winning prior.
    top = sum(a for a, g in zip(p, gaps) if not g)
    left, right = 0, top.denominator.bit_length() - top.numerator.bit_length() + 1
    while right - left > 1:
        k = (left + right) // 2
        if residual(dyadic(k)) > 0:
            right = k
        else:
            left = k
    lo, hi = dyadic(right), dyadic(left)
    for _ in range(64):
        mid = (lo + hi) / 2
        if residual(mid) > 0:
            lo = mid
        else:
            hi = mid

    # The bracket now straddles at most one rounding boundary per probability.
    result = []
    for a, g in zip(p, gaps):
        small, large = float(a / (hi + g)), float(a / (lo + g))
        if small != large:
            if nextafter(small, inf) != large:
                raise ArithmeticError("unresolved posterior interval")
            threshold = (Fraction(small) + Fraction(large)) / 2
            sign = residual(a / threshold - g)
            if sign <= 0:
                small = large if sign < 0 else float(threshold)
        if small == 0:
            raise ArithmeticError("reverse KL erased a positive probability")
        result.append(small)
    return result


def _improve(rule, p, q, best, t):
    if rule == "max":
        return [float(i == best) for i in range(len(q))]
    if rule == "prior" or min(q) == q[best]:
        return list(map(float, p))
    gaps = tuple((Fraction(q[best]) - Fraction(x)) / t for x in q)
    return _forward(p, gaps) if rule == "forward" else _reverse(p, gaps)


def _action(rows, values):
    # Do not deduplicate outcomes by child identity. Each row carries its own mass.
    terms = zip(_weights(rows), rows)
    return float(sum(p * (r + d * Fraction(values[j])) for p, (_, r, d, j) in terms))


def solve(graph, rule):
    """Return fresh values, action scores, probabilities, and local readout slots."""
    if rule not in ("prior", "max", "forward", "reverse"):
        raise ValueError("unknown policy rule")
    levels, states, actions, outcomes = _read(graph)
    values = [float(v) for v, *_ in states]
    q = [0.0] * len(actions)
    policy = q.copy()
    best = [-1] * len(states)
    mode = best.copy()
    for level in reversed(range(len(levels) - 1)):
        for s in range(levels[level], levels[level + 1]):
            v, m, t, stop = states[s]
            start = states[s - 1][-1] if s else 0
            if start == stop:
                continue
            p = _weights(actions[start:stop])
            for a in range(start, stop):
                left = actions[a - 1][-1] if a else 0
                q[a] = _action(outcomes[left : actions[a][-1]], values)
            scores = q[start:stop]
            best[s] = scores.index(max(scores))
            pi = _improve(rule, p, scores, best[s], t)
            policy[start:stop] = pi
            mode[s] = pi.index(max(pi))
            # The fixed and hard rules have exact rational laws. For KL, remove residual mass error in the reported probabilities before taking the raw expectation.
            mass = p if rule == "prior" else tuple(map(Fraction, pi))
            mean = sum(x * Fraction(y) for x, y in zip(mass, scores)) / sum(mass)
            values[s] = float(m * v + (1 - m) * mean)
    return {"values": values, "q": q, "policy": policy, "best": best, "mode": mode}
