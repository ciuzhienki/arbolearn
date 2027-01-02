"""Direct two-list verification of ordered weights on the fixed feature grid."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product

from ordered import interval, kernel
from verify import MAX, require


def boundary():
    ratios = set()
    for e in range(64):
        for value in (2**e - 1, 2**e, 2**e + 1):
            if value:
                ratios.update((F(value), F(1, value)))
        count = MAX >> e
        for value in (count * 2**e - 1, count * 2**e, count * 2**e + 1):
            if value <= MAX:
                ratios.update((F(value, count), F(count, value)))
    for a in ratios:
        require(interval(a) <= a < 2 * interval(a), "interval")
    biggest = F(0)
    for a, b in product(sorted(ratios), repeat=2):
        q = kernel(a, b)
        w = (b - a) / (a + b)
        require(b * q - a * kernel(b, a) == b - a, "balance")
        require(abs(q - w) * 64 <= w**2, "closeness")
        if w:
            biggest = max(biggest, abs(q - w) / w**2)
    print(
        "boundary",
        len(ratios),
        len(ratios) ** 2,
        "max fraction",
        float(biggest),
        flush=True,
    )


def joint(counts, m, x):
    """First proposal accepted by either role. Finish the other independently."""
    norm = sum(p * max(a, b) for p, a, b in zip(counts, m, x, strict=True))
    left, right = ([p * v for p, v in zip(counts, f, strict=True)] for f in (m, x))
    u = [q / sum(left) for q in left]
    pi = [q / sum(right) for q in right]
    table = defaultdict(F)
    for i, (p, a, b) in enumerate(zip(counts, m, x, strict=True)):
        table[i, i] += p * min(a, b) / norm
        if a > b:
            for j, weight in enumerate(pi):
                table[i, j] += p * (a - b) * weight / norm
        if a < b:
            for j, weight in enumerate(u):
                table[j, i] += p * (b - a) * weight / norm
    require(sum(table.values()) == 1, "joint probability")
    return dict(table), u, pi


def check(counts, m, x):
    n = len(counts)
    indices = range(n)
    law, u, pi = joint(counts, m, x)
    q = {
        (i, j): kernel(x[i] / m[i], x[j] / m[j]) for i, j in product(indices, repeat=2)
    }
    mean = [F(0)] * n
    moments = [[F(0)] * n for _ in indices]
    for (i, j), p in law.items():
        for (k, l), r in law.items():
            y = [F(0)] * n
            y[i] += q[i, l] / 2
            y[l] -= q[i, l] / 2
            y[k] += q[k, j] / 2
            y[j] -= q[k, j] / 2
            for a, value in enumerate(y):
                mean[a] += p * r * value
                for b, other in enumerate(y):
                    moments[a][b] += p * r * value * other
    lower = 0
    for i in indices:
        require(mean[i] == u[i] - pi[i], "two-list mean")
        diff = u[i] - pi[i]
        lower += diff**2 / (u[i] + pi[i]) - max(0, diff) ** 3 / (
            6 * u[i] * (u[i] + pi[i])
        )
        lower += max(0, -diff) ** 3 / (3 * (u[i] + pi[i]) ** 2)
        for j in indices:
            moments[i][j] -= mean[i] * mean[j]
    error = sum(moments[i][i] for i in indices)
    require(0 <= error <= 2 * lower, "label")

    def var(features):
        return sum(
            moments[i][j] * features[i] * features[j]
            for i, j in product(indices, repeat=2)
        )

    for tail in product((-1, 1), repeat=n - 1):
        require(0 <= var((1, *tail)) <= 4 * lower, "signs")
    vectors = [(1, 0), (F(-3, 5), F(4, 5)), (0, -1), (F(5, 13), F(12, 13))]
    risk = sum(var(axis) for axis in zip(*vectors[:n], strict=True))
    require(0 <= risk <= 4 * lower, "non-collinear")


def run():
    count = 0
    for prior in ((1, 5), (1, 1, 1), (13, 5, 2), (1, 1, 3, 16)):
        levels = (F(1, 4), F(2, 3), F(1)) if len(prior) <= 3 else (F(1, 4), F(1))
        for m, x in product(product(levels, repeat=len(prior)), repeat=2):
            check(prior, m, x)
            count += 1
    print("joint", count, "menus", flush=True)


if __name__ == "__main__":
    run()
    boundary()
