"""Independent first-packet checks and a pooled query bound at the actual integer targets."""

import math
from fractions import Fraction
from itertools import chain

from frozen import H, L, check
from gradients import gradient
from oracle import linear


def discrepancy(want, got):
    peak = max(abs(a - b) for a, b in zip(want, got, strict=True))
    check(
        math.isfinite(peak) and peak < 1e-11 and all(map(math.isfinite, got)),
        "first packet changed",
    )
    return peak


def witness(job, menu):
    """Recompute both labels from the actual lists, without shared Rust arithmetic."""
    p, m = menu
    ids, lists, signed, budget = job.first
    check(
        len(lists) == 4
        and all(lists)
        and ids == tuple(sorted(set(ids)))
        and 0 <= ids[0]
        and ids[-1] < len(p),
        "bad paid union",
    )
    check(set(chain.from_iterable(lists)) == set(range(len(ids))), "omitted query")
    lists = tuple(tuple(ids[j] for j in row) for row in lists)
    paid = {i: m[i] for i in ids}
    old = gradient.correct(
        p, L, H, lists, {i: (v, 0.0) for i, v in paid.items()}
    ).signed
    previous = discrepancy(old, signed)
    # Reverse the complete ticket word before dropping repeats. Cache equal orders.
    means = {}
    projected = []
    for k in range(4):
        full = tuple(chain.from_iterable(lists[k:] + lists[:k]))
        for stream in (full, reversed(full)):
            order = tuple(dict.fromkeys(stream))
            if order not in means:
                mass, truth = linear.sequence(p, L, H, 4, order, paid, "integer")
                check(mass > 0 and sum(truth) == 1, "bad order law")
                means[order] = tuple(map(float, truth))
            projected.append(means[order])
    average = [math.fsum(col) / 8 for col in zip(*projected, strict=True)]
    return previous, discrepancy(average, budget)


def bound(menus):
    """Relax the charge upward, even when menu budgets can differ."""
    from costfloor import cert

    grid = 1 << 72
    cost = 0
    cases = []
    for p, m in menus:
        total = sum(p)
        for a in p:
            left = (total - a) * L
            denom = (left + a * H) ** 4
            cost += grid - grid * left**4 // denom
        cases.append(([a * b for a, b in zip(p, m, strict=True)], [a * L for a in p]))
    mean = Fraction(cost, grid * len(cases))
    floor = cert.pooled_lower_bound(cases, mean)
    # Round the published bound down as well.
    return mean, (10**15 * floor.numerator) // floor.denominator


def check_group(jobs):
    check(all(job.block == i for i, job in enumerate(jobs)), "wrong block order")
    if jobs[0].task == "boards":
        check(len({(j.stamp, j.slots) for j in jobs}) == 1, "changed positions")
    menus = list(chain.from_iterable(j.menus for j in jobs))
    previous = maxgap = 0.0
    for job in jobs:
        old, new = witness(job, (job.menus or jobs[0].menus)[0])
        previous = max(previous, old)
        maxgap = max(maxgap, new)
    return len(menus), previous, maxgap, *bound(menus)
