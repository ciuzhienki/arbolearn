"""Exact absorption and compressed two-role reply laws."""

from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations, pairwise, product
from math import prod


def extra():
    for k in (2, 4):
        yield (2, 5, 1, 1), k, 1, 7, (1, 7, 4, 2), (6, 2, 1, 4)
        yield (5, 1, 1, 1, 1), k, 1, 8, (2, 4, 6, 2, 7), (7, 1, 2, 4, 3)
        yield (1,) * 5, k, 2, 9, (5, 6, 7, 8, 9), (2, 4, 6, 8, 9)
        yield (1, 1, 3), k, 1, 3, (1, 2, 3), (3, 2, 1)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def support(counts):
    return tuple(i for i, v in enumerate(counts) if v)


def raw_law(case):
    """Eliminate only loops which do not change either winner or the record."""
    counts, _, lo, hi, m, x = case
    total = hi * sum(counts)
    ordinary = []
    for i in support(counts):
        cuts = sorted({lo, m[i], x[i], hi})
        for low, high in pairwise(cuts):
            ordinary.append((i, low, F(counts[i] * (high - low), total)))

    @cache
    def visit(known, terminal, a=None, b=None):
        out = defaultdict(F)
        first = a if a is not None else terminal
        second = b if b is not None else terminal
        out[(), first, second] = F(lo, hi)
        stay = 0
        for i, u, probability in ordinary:
            left = i if a is None and u < m[i] else a
            right = i if b is None and u < x[i] else b
            unseen = i not in known
            if not unseen and (left, right) == (a, b):
                stay += probability
                continue
            tail = visit(known | {i}, terminal, left, right)
            for (block, p, q), value in tail.items():
                sequence = (i, *block) if unseen else block
                out[sequence, p, q] += probability * value
        return {k: v / (1 - stay) for k, v in out.items()}

    return visit


def compressed(case, *, ablate=None):
    counts, _, lo, hi, m, x = case
    stop = lo * sum(counts)
    labels = support(counts)

    @cache
    def visit(known, terminal, a=None, b=None, force_visible=False):
        # Partition the rank interval by actual accepting sets.
        visible = stop + (hi - lo) * sum(counts[i] for i in labels if i not in known)
        hits = []
        if not force_visible and ablate != "drop":
            for i in known:
                left = m[i] if a is None else lo
                right = x[i] if b is None else lo
                common = min(left, right) - lo
                if common:
                    hits.append((i, i, counts[i] * common))
                if left > right:
                    hits.append((i, b, counts[i] * (left - right)))
                if right > left:
                    hits.append((a, i, counts[i] * (right - left)))
        bound = visible + sum(hit[2] for hit in hits)
        out = defaultdict(F)
        for i, j, size in hits:
            tail = visit(known, terminal, i, j, ablate == "once")
            for key, value in tail.items():
                out[key] += F(size, bound) * value
        end = F(visible, bound)
        out[(), terminal if a is None else a, terminal if b is None else b] += end * F(
            stop, visible
        )
        for i in labels:
            if i in known or lo == hi:
                continue
            chance = end * F((hi - lo) * counts[i], visible)
            # The same rank decides both ordinary acceptances.
            lower, upper = sorted((m[i], x[i]))
            for width, s, t in (
                (lower - lo, i, i),
                (upper - lower, i if m[i] > x[i] else None, i if x[i] > m[i] else None),
                (hi - upper, None, None),
            ):
                if not width:
                    continue
                left = s if a is None else a
                right = t if b is None else b
                tail = visit(known | {i}, terminal, left, right)
                for (block, p, q), value in tail.items():
                    out[(i, *block), p, q] += chance * F(width, hi - lo) * value
        return dict(out)

    return visit


def closed(case):
    """From the first acceptance by either role, using an unconditioned tail."""
    c, _, _, _, m, x = case
    labels = support(c)
    u = {i: c[i] * m[i] for i in labels}
    v = {i: c[i] * x[i] for i in labels}
    total = sum(max(u[i], v[i]) for i in labels)
    out = {}
    for i, j in product(labels, repeat=2):
        z = min(u[i], v[i]) if i == j else 0
        z += max(0, u[i] - v[i]) * F(v[j], sum(v.values()))
        z += max(0, v[j] - u[j]) * F(u[i], sum(u.values()))
        if z:
            out[i, j] = z / total
    return out


def first_two(case, law):
    counts, k = case[:2]
    labels = support(counts)
    prior = {i: F(counts[i], sum(counts)) for i in labels}
    starts = defaultdict(F)
    for ends in product(labels, repeat=k):
        starts[frozenset(ends), *ends[:2]] += prod(prior[i] for i in ends)
    output = defaultdict(F)
    first = defaultdict(F)
    for (known, t, s), v in starts.items():
        for (block, i, j), p in law(known, t).items():
            first[known.union(block), s, i, j] += v * p
    for (known, s, i, j), v in first.items():
        for (_, a, b), p in law(known, s).items():
            output[(i, j), (a, b)] += v * p
    return dict(output)


def verify(case):
    labels = support(case[0])
    direct, gap = raw_law(case), compressed(case)
    records = entries = 0
    for n in range(1, len(labels) + 1):
        for known in map(frozenset, combinations(labels, n)):
            for t in known:
                result = gap(known, t)
                check(sum(result.values()) == 1, "nonunit gap law")
                check(direct(known, t) == result, (case, known, t))
                records += len({block for block, _, _ in result})
                entries += len(result)
    joint = closed(case)
    check(sum(joint.values()) == 1, "nonunit joint law")
    expected = {(i, j): a * b for i, a in joint.items() for j, b in joint.items()}
    check(first_two(case, gap) == expected, ("dependence", case))
    direct.cache_clear()
    gap.cache_clear()
    return records, entries, len(expected)
