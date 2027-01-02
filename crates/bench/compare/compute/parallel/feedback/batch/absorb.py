"""Enumerate terminal assignments and absorb both acceptance events directly."""

from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod


def lists(counts, lo, hi, m, x):
    """Independent process on a list whose last proposal is already sampled."""
    size = sum(counts) * hi
    branches = []
    for i, count in enumerate(counts):
        if not count:
            continue
        lower, upper = sorted((m[i], x[i]))
        for width, a, b in (
            (lower - lo, i, i),
            (upper - lower, i if m[i] > x[i] else None, i if x[i] > m[i] else None),
            (hi - upper, None, None),
        ):
            if width:
                branches.append((i, a, b, F(count * width, size)))

    @cache
    def law(known, terminal):
        @cache
        def visit(block, student, teacher):
            stay, weights = 0, defaultdict(F)
            a = terminal if student is None else student
            b = terminal if teacher is None else teacher
            weights[block, a, b] = F(lo, hi)
            for i, new_a, new_b, prob in branches:
                order = block if i in known or i in block else (*block, i)
                left = new_a if student is None else student
                right = new_b if teacher is None else teacher
                if (order, left, right) == (block, student, teacher):
                    stay += prob
                else:
                    for result, mass in visit(order, left, right).items():
                        weights[result] += prob * mass
            return {key: weight / (1 - stay) for key, weight in weights.items()}

        rows = {}
        for (block, a, b), mass in visit((), None, None).items():
            left, right = rows.setdefault(block, (defaultdict(F), defaultdict(F)))
            left[a] += mass
            right[b] += mass
        visit.cache_clear()
        return rows

    return law


def enumerate_assignments(counts, k, lo, hi, m, x):
    """Report off-diagonal pair masses including the probability of the history."""
    p = {i: F(c, sum(counts)) for i, c in enumerate(counts) if c}
    law = lists(counts, lo, hi, m, x)

    def extend(ends, known, blocks, weight, left, right, pairs):
        if len(blocks) == k:
            yield (tuple(sorted(ends)), blocks), weight, pairs
            return
        for block, (a, b) in law(known, ends[len(blocks)]).items():
            chance = sum(a.values())
            mixed = defaultdict(F, {pair: chance * v for pair, v in pairs.items()})
            for us, them in ((a, right), (left, b)):
                for i, wi in us.items():
                    for j, wj in them.items():
                        if i != j:
                            mixed[i, j] += wi * wj

            def merge(old, new, chance):
                return {
                    i: old.get(i, 0) * chance + new.get(i, 0) * weight
                    for i in old.keys() | new.keys()
                }

            yield from extend(
                ends,
                known.union(block),
                (*blocks, block),
                weight * chance,
                merge(left, a, chance),
                merge(right, b, chance),
                dict(mixed),
            )

    for ends in product(p, repeat=k):
        prob = prod(p[t] for t in ends)
        yield from extend(ends, frozenset(ends), (), prob, {}, {}, {})
    law.cache_clear()


def flow(m, x, pairs, k):
    """Send the correction on each ordered edge instead of combining orientations."""
    result = defaultdict(F)
    for (i, j), weight in pairs.items():
        a, b = m[i] * x[j], x[i] * m[j]
        change = weight * F(a - b, (a + b) * k * (k - 1))
        result[i] += change
        result[j] -= change
    return tuple(result[i] for i in range(len(m)))


def target(counts, m, x):
    a = [c * u for c, u in zip(counts, m, strict=True)]
    b = [c * v for c, v in zip(counts, x, strict=True)]
    return tuple(F(i, sum(a)) - F(j, sum(b)) for i, j in zip(a, b, strict=True))
