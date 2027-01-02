"""Absorb all hidden iid proposals, independently of the discovery-order formulas."""

from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import cache
from itertools import product

import one


def distribution(p, s, m, x):
    @cache
    def visit(prefix, a, b):
        moves = defaultdict(F)
        stay = F(0)
        for i, prob in enumerate(p):
            order = prefix if i in prefix else (*prefix, i)
            last = None if a is None else i if b is None else b
            moves[order, a, last] += prob * s
            if a is None:
                accept = (1 - s) * m[i]
                follow = ((accept, i, None), (1 - s - accept, None, None))
            elif b is None:
                follow = ((x[i] - s, a, i), (1 - x[i], a, None))
            else:
                follow = ((1 - s, a, b),)
            for chance, proxy, teacher in follow:
                weight = prob * chance
                if not weight:
                    continue
                if (order, proxy, teacher) == (prefix, a, b):
                    stay += weight
                else:
                    for event, freq in visit(order, proxy, teacher).items():
                        moves[event] += weight * freq
        return {event: weight / (1 - stay) for event, weight in moves.items()}

    result = visit((), None, None)
    visit.cache_clear()
    return result


def normalized(p, z):
    raw = [w * x for w, x in zip(p, z, strict=True)]
    return tuple(x / sum(raw) for x in raw)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def l2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b, strict=True))


def ratio(risk, pi, u):
    if pi == u:
        check(risk == 0, "positive variance at agreement")
        return 0.0

    def decimal(x):
        return Decimal(x.numerator) / x.denominator

    with localcontext() as ctx:
        ctx.prec = 65
        kl = sum(decimal(x) * decimal(x / y).ln() for x, y in zip(pi, u, strict=True))
        return float(decimal(risk) / kl)


def audit(p, s, m, x):
    outcomes = distribution(p, s, m, x)
    check(sum(outcomes.values()) == 1, "ticket law")
    pi = normalized(p, x)
    u = normalized(p, m)
    n = len(p)
    orders = defaultdict(F)
    success = 0
    raw = 0
    _, q = one.prepare(p, s, m)
    for (order, a, b), weight in outcomes.items():
        orders[order] += weight
        value = list(u)
        if a is not None:
            success += weight
            c, d = x[a] * m[b], x[b] * m[a]
            value[a] += (c - d) / (q * (c + d))
            value[b] -= (c - d) / (q * (c + d))
        raw += weight * l2(value, pi)
    check(success == q, "missing or extra proxy acceptances")
    out = [0] * n
    risk = 0
    two = 0
    paid = 0
    for order, chance in orders.items():
        seen = {i: x[i] for i in order}
        for a, b, weight in one.edges(p, s, m, seen, order):
            check(
                outcomes.get((order, a, b), 0) == chance * weight,
                "wrong conditional pair",
            )
        value = one.label(p, s, m, seen, order)
        check(sum(value) == 1, "total mass")
        risk += chance * l2(value, pi)
        for i in range(n):
            out[i] += chance * value[i]
        if n == 2:
            two += chance * l2(one.binary(p, s, m, seen), pi)
            if len(seen) == 2:
                paid += chance
    check(tuple(out) == pi and risk <= raw, "wrong mean or second moment")
    if n == 2:
        check(paid == one.both(p[0], s), "both labels")
        check(two == (1 / paid - 1) * l2(pi, u) <= risk, "binary optimum")
    general = 2 * min(F(9, 8), 2 / (1 + s * s)) * (2 - s) / (1 - s)
    check(ratio(raw, pi, u) <= general, "raw inequality")
    sharp = 4 / (1 - s * s)
    check(ratio(two, pi, u) <= sharp, "binary inequality")
    return (
        ratio(raw, pi, u) / float(sharp),
        ratio(risk, pi, u) / float(sharp),
        ratio(two, pi, u) / float(sharp),
        float(risk / raw) if raw else 1.0,
    )


def grid():
    for s in (F(1, 50), F(1, 5), F(1, 2), F(9, 10), F(999, 1000)):
        values = (s, (1 + s) / 2, F(1))
        for counts in ((1, 1), (1, 99), (1, 2, 7), (1, 1, 998)):
            p = tuple(F(i, sum(counts)) for i in counts)
            options = list(product(values, repeat=len(p)))
            for m, x in product(options, repeat=2):
                yield p, s, m, x


def lower(s, eps):
    p = (eps, 1 - eps)
    m = (F(1), s / (1 - eps))
    x = (1 - eps, m[1])
    return audit(p, s, m, x)


def summary():
    from statistics import median

    records = []
    for args in grid():
        records.append(audit(*args))
    reduced = [r for _, _, _, r in records if r != 1]
    print(
        "cases",
        len(records),
        "strict reductions",
        len(reduced),
        "median",
        median(reduced),
    )
    print("max ratios to binary lower bound", *map(max, zip(*records, strict=True)))
    for s in (F(1, 20), F(1, 2), F(9, 10), F(999, 1000)):
        print("rare", s, *lower(s, F(1, 10**9)))


if __name__ == "__main__":
    summary()
