"""Check linearized one-list risk in all directions on a finite exact grid."""
# usage: python3 -BS flat.py

from fractions import Fraction as F
from itertools import combinations, pairwise, permutations, product
from math import prod

from estimate import Conditional
from overlap import moments, require, settings

MENUS = [(1, 1), (1, 2, 7), (5, 3, 2, 1), (1, 1, 1, 1, 1), (1, 31, 1024, 32768)]


def square(n):
    return [[F(0)] * n for _ in range(n)]


def edges(g, i, j, b):
    g[i][j] += b
    g[j][i] += b
    g[i][i] -= b
    g[j][j] -= b


def scaled(a, scale):
    return [[x * scale for x in row] for row in a]


def add(a, b, scale=1):
    for i, j in product(range(len(a)), repeat=2):
        a[i][j] += b[i][j] * scale


def difference(a, b):
    result = [row.copy() for row in a]
    add(result, b, -1)
    return result


def gram(g):
    n = len(g)
    return [[sum(row[i] * row[j] for row in g) for j in range(n)] for i in range(n)]


def trace(a):
    return sum(row[i] for i, row in enumerate(a))


def minors(a):
    n = len(a)
    require(all(not sum(row) for row in a), "shift invariance")
    require(all(a[i][j] == a[j][i] for i, j in combinations(range(n), 2)), "symmetry")
    # Directions differing by a constant are equivalent. Fix the final
    # coordinate to zero and test every nonempty principal minor.
    count = 0
    for size in range(1, n):
        for sub in combinations(range(n - 1), size):
            total = F(0)
            for perm in permutations(sub):
                inversions = sum(x > y for x, y in combinations(perm, 2))
                value = prod(a[i][j] for i, j in zip(sub, perm, strict=True))
                total += (-1) ** inversions * value
            require(total >= 0, "negative principal minor")
            count += 1
    return count


def subset_transform(p, s, a, group):
    n = len(p)
    r = sum(p[i] for i in group)
    stop = 1 - (1 - s) * r
    scale = s * a / stop / (1 - (1 - a) * r)
    mat = square(n)
    for i, j in combinations(group, 2):
        edges(mat, i, j, scale * p[i] * p[j])
    return s * r / stop, mat


def records(p, s, a):
    n = len(p)
    full = frozenset(range(n))
    ordered = square(n)
    pooled = square(n)
    aggregates = {}
    count = 0
    for k in range(1, n + 1):
        for group in combinations(range(n), k):
            total = square(n)
            prob = F(0)
            for order in permutations(group):
                data = Conditional([p[i] for i in order], [a] * k, [a] * k, s)
                require(data.probability > 0, "record probability")
                deriv = square(n)
                for i, row in data.rows():
                    for j, w in enumerate(row):
                        if i != j:
                            edges(deriv, order[i], order[j], w / 2)
                require(all(not sum(row) for row in deriv), "record shift")
                prob += data.probability
                add(total, deriv, data.probability)
                add(ordered, gram(deriv), data.probability)
                count += 1
            add(pooled, gram(total), 1 / prob)
            key = frozenset(group)
            aggregates[key] = (prob, total)
            cumulative = square(n)
            mass = F(0)
            for support, (weight, matrix) in aggregates.items():
                if support <= key:
                    mass += weight
                    add(cumulative, matrix)
            require(
                (mass, cumulative) == subset_transform(p, s, a, key), "subset gradient"
            )
            if key == full:
                require(mass == 1, "missing orders")
                mu = cumulative
    return count, mu, ordered, pooled


def projection(p, mu):
    """Compute Var(E[h|Y]) as a quadratic form, directly from the edge kernel."""
    n = len(p)
    out = square(n)
    for i in range(n):
        expected = square(n)
        for j in range(n):
            if i != j:
                edges(expected, i, j, p[j] / 2)
        add(out, gram(difference(expected, mu)), p[i])
    return out


def compare(menu, s, a):
    n = len(menu)
    p = [F(x, sum(menu)) for x in menu]
    count, mu, ordered, pooled = records(p, s, a)
    spread = [
        [(p[i] if i == j else 0) - p[i] * p[j] for j in range(n)] for i in range(n)
    ]
    require(mu == scaled(spread, -1), "mean derivative")
    mean_square = gram(mu)
    add(ordered, mean_square, -1)
    add(pooled, mean_square, -1)
    t, d, b = moments(s, a)
    first = projection(p, mu)
    formula = scaled(spread, 1 + sum(prob * prob for prob in p))
    add(formula, mean_square, -3)
    require(scaled(first, 4) == formula, "conditional projection")
    tau = difference(spread, mean_square)
    raw = scaled(tau, t)
    add(raw, first, 2 * (d - t))
    add(raw, mean_square, b)
    if menu == MENUS[-1] and a == s == F(1, 50):
        wrong = scaled(tau, (t + d) / 2)
        add(wrong, mean_square, b)
        gap = difference(wrong, ordered)[0][0]
        require(gap < 0, "missing failure control")
        print("failed prediction", gap, float(gap))
    relaxed = scaled(tau, d)
    add(relaxed, mean_square, b)
    bound = scaled(spread, 1 / (1 - s))
    chain = [square(n), pooled, ordered, raw, relaxed, bound]
    checked = sum(minors(difference(y, x)) for x, y in pairwise(chain))
    return count, checked, *(trace(k) / trace(bound) for k in (pooled, ordered, raw))


def main():
    samples = orders = checked = 0
    largest = [F(0)] * 3
    for menu, (s, a) in product(MENUS, settings()):
        count, tests, *stats = compare(menu, s, a)
        print(menu, s, a, count, tests, *stats, flush=True)
        samples += 1
        orders += count
        checked += tests
        largest = [max(x, y) for x, y in zip(largest, stats, strict=True)]
    print("menus, records and minors", samples, orders, checked)
    print("largest trace ratios", *map(float, largest))


if __name__ == "__main__":
    main()
