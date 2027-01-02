"""Redistribute the exact tagged-list law without guessing the omitted cuts."""

import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import chain, permutations, product
from math import prod
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from absorb import enumerate_assignments, flow, lists, target
from verify import examples, l2, require


def extra():
    yield (3, 2, 1), 5, 1, 5, (4, 2, 1), (1, 2, 4)
    yield (13, 1), 6, 2, 9, (2, 9), (9, 2)
    yield (5, 2, 3, 1), 3, 1, 4, (1, 4, 1, 4), (4, 1, 4, 1)
    yield (2, 0, 7), 4, 3, 9, (3, 3, 6), (4, 8, 8)
    yield (3, 1, 1), 4, 1, 6, (2, 2, 6), (2, 2, 1)
    yield (1, 2, 3), 2, 4, 4, (4, 4, 4), (4, 4, 4)


def cases():
    yield from examples()
    yield from extra()


def add(table, key, mass, edges, scale=1):
    current, totals = table.setdefault(key, (0, defaultdict(F)))
    for edge, v in edges.items():
        totals[edge] += v * scale
    table[key] = current + mass * scale, totals


def collect(case):
    c, k, *_ = case
    fine, uncut, support, ordered, sets = {}, {}, {}, {}, {}
    labels = [i for i, v in enumerate(c) if v]
    count = 0
    for record, p, mixed in enumerate_assignments(*case):
        add(fine, record, p, mixed)
        count += 1
    for (ends, blocks), (p, mixed) in fine.items():
        births = tuple(chain.from_iterable(blocks))
        group = tuple(sorted(set(ends)))
        add(uncut, (ends, births), p, mixed)
        add(support, (group, births), p, mixed)
    # Redistribute using an independent copy of the terminal stream given its support.
    arrivals = defaultdict(Counter)
    for vector in product(labels, repeat=k):
        order = tuple(dict.fromkeys(vector))
        arrivals[tuple(sorted(order))][order] += prod(c[i] for i in vector)
    for (head, tail), (p, mixed) in support.items():
        candidates = arrivals[head]
        n = sum(candidates.values())
        for order in permutations(head):
            add(ordered, order + tail, p, mixed, F(candidates[order], n))
        add(sets, tuple(sorted(head + tail)), p, mixed)
    return count, (fine, uncut, support, ordered, sets)


def moments(table, case, phi):
    c, k, _, _, m, x = case
    mass = error = capped = F(0)
    mean = [F(0)] * len(c)
    for p, pairs in table.values():
        require(p > 0, "positive record")
        mass += p
        weighted = flow(m, x, pairs, k)
        for i, z in enumerate(weighted):
            mean[i] += z
        error += l2(weighted) / p
        capped += phi(weighted, k // 2 + 1) / p
    mu = target(c, m, x)
    require(mass == 1 and tuple(mean) == mu, "unbiasedness")
    return error - l2(mu), capped - l2(mu)


def direct_two(c, lo, hi, m, x):
    total = sum(c.values())
    law = lists(list(c.values()), lo, hi, list(m.values()), list(x.values()))
    records = defaultdict(lambda: [F(0), defaultdict(F)])
    for i, j in product(c, repeat=2):
        prior = F(c[i] * c[j], total * total)
        begin = tuple(dict.fromkeys((i, j)))
        known = frozenset(begin)
        for left, (am, ax) in law(known, i).items():
            for right, (bm, bx) in law(known.union(left), j).items():
                seq = begin + left + right
                values = records[seq]
                values[0] += prior * sum(am.values()) * sum(bm.values())
                for r, s in ((am, bx), (bm, ax)):
                    for a, u in r.items():
                        for b, v in s.items():
                            values[1][a, b] += prior * u * v
    law.cache_clear()
    return records
