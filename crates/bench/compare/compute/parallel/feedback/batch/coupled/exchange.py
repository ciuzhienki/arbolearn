"""Exact verification of conditioning on an unordered pair of accepted roles."""
# usage: python3 -BS exchange.py

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import factorial, prod

from joint import check, closed
from sparse import l2, target
from support import phi


def roles(i, j, m, x):
    if i == j:
        return F(1, 2)

    def first(a, b):
        return max(m[a] - x[a], 0) * x[b] + max(x[b] - m[b], 0) * m[a]

    a = first(i, j)
    return F(a, a + first(j, i))


def domain(law, m, x):
    pairs = defaultdict(F)
    selected = defaultdict(F)
    for (i, j), pr in law.items():
        key = tuple(sorted((i, j)))
        pairs[key] += pr
    for (i, j), mass in pairs.items():
        h = 2 * roles(i, j, m, x) - 1
        if i != j:
            check(law.get((i, j), 0) == mass * (1 + h) / 2, "orientation")
            check(law.get((j, i), 0) == mass * (1 - h) / 2, "reverse")
        selected[i, h] += mass / 2
        selected[j, -h] += mass / 2
    check(sum(selected.values()) == 1, "slot probabilities")
    return pairs, selected


def edge(i, j, m, x, f):
    if f is not None:
        return F(f[j] - f[i], 2)
    a, b = m[i] * x[j], x[i] * m[j]
    return F(a - b, a + b)


def integrated(i, j, r, t, m, x, f):
    """Check both conditional paths at the edge level."""
    first = (i, j)
    second = (r, t)
    p = roles(i, j, m, x)
    q = roles(r, t, m, x)
    out = [F(0)] * len(m)
    direct = out.copy()
    for h, k in product(range(2), repeat=2):
        a, b = first[h], second[k]
        u, v = (p, 1 - p)[h], (q, 1 - q)[k]
        w = (1 - (2 * u - 1) * (2 * v - 1)) / 4
        value = w * edge(a, b, m, x, f)
        out[a] += value
        out[b] -= value
        for l, s in ((a, second[1 - k]), (first[1 - h], b)):
            val = u * v * edge(l, s, m, x, f) / 2
            direct[l] += val
            direct[s] -= val
    check(out == direct, "conditional cross expectation")
    return tuple(out)


def vector(draw, table):
    k = len(draw)
    total = [F(0)] * len(next(iter(table.values())))
    for a, b in combinations(draw, 2):
        for i, x in enumerate(table[a, b]):
            total[i] += x
    return tuple(t * 2 / (k * (k - 1)) for t in total)


def pay(distribution, table, mu, k):
    """Exchangeability reduces the number of K-tuples without sampling."""
    moment = F(0)
    mean = [F(0)] * len(mu)
    count = 0
    for draw in combinations_with_replacement(distribution, k):
        count += 1
        copies = factorial(k) // prod(factorial(n) for n in Counter(draw).values())
        prob = copies * prod(distribution[t] for t in draw)
        y = vector(draw, table)
        moment += prob * phi(y, k // 2 + 1)
        for j, t in enumerate(y):
            mean[j] += prob * t
    check(tuple(mean) == mu, ("gradient", mean, mu))
    return moment - l2(mu), count


def trial(case, f=None):
    c, k, _, _, m, x = case
    law = closed(case)
    unordered, short = domain(law, m, x)

    def basis(i, j, weight):
        t = weight * edge(i, j, m, x, f)
        v = [F(0)] * len(m)
        v[i] += t
        v[j] -= t
        return v

    def cross(a, b):
        y = basis(a[0], b[1], F(1, 2))
        z = basis(b[0], a[1], F(1, 2))
        return tuple(t + u for t, u in zip(y, z, strict=True))

    raw = {(a, b): cross(a, b) for a, b in product(law, repeat=2)}
    full = {
        (a, b): integrated(*a, *b, m, x, f) for a, b in product(unordered, repeat=2)
    }
    coin = {
        (a, b): basis(a[0], b[0], 1 - a[1] * b[1]) for a, b in product(short, repeat=2)
    }
    if f is None:
        mu = target(c, m, x)
    else:
        check(not any(target(c, m, x)), "proportionality")
        w = [v * n for v, n in zip(m, c, strict=True)]
        u = [F(a, sum(w)) for a in w]
        avg = sum(p * t for p, t in zip(u, f, strict=True))
        mu = tuple(p * (avg - t) for p, t in zip(u, f, strict=True))
        limit = 2 * sum(p * (avg - t) ** 2 for p, t in zip(u, f, strict=True)) / k

    previous, a = pay(law, raw, mu, k)
    both, b = pay(unordered, full, mu, k)
    one, d = pay(short, coin, mu, k)
    check(0 <= both <= min(previous, one), "conditional contraction")
    if f is not None:
        check(one <= limit, ("tangent", one, limit))
    return (previous, both, one), a + b + d


def cases():
    entries = [
        ((2, 1, 4), (3, 4, 5), (2, 2, 4)),
        ((2, 1, 4), (2, 2, 4), (3, 4, 5)),
        ((1, 2, 3), (2, 3, 4), (2, 4, 1)),
        ((2, 2, 1, 3), (5, 4, 3, 2), (2, 1, 5, 6)),
        ((3, 1, 2, 1), (4, 3, 5, 2), (4, 3, 2, 3)),
    ]
    for k in range(2, 6):
        for c, m, x in entries:
            yield (c, k, 1, 6, m, x), None
        for factor in (1, 2, 3):
            m = (1, 2, 3)
            x = tuple(i * factor for i in m)
            for left, right in ((m, x), (x, m)) if factor > 1 else ((m, m),):
                case = ((3, 2, 1), k, 1, 10, left, right)
                yield case, None
                yield case, (0, 1, -3)


if __name__ == "__main__":
    stats = Counter()
    for j, (case, direction) in enumerate(cases()):
        (base, rb, one), count = trial(case, direction)
        stats["cases"] += 1
        stats["multisets"] += count
        stats["local" if direction else "finite"] += 1
        stats["strict" if rb < base else "equal"] += 1
        stats["shortcut dearer"] += one > base
        if j < 2:
            print(case[1], base, rb, one)
    check(
        min(stats[name] for name in ("strict", "equal", "shortcut dearer")) > 0,
        "controls",
    )
    print(dict(stats))
