"""Evaluate the symmetrized condition by rational substitution."""
# usage: python3 -BS direct.py

from fractions import Fraction as F
from itertools import combinations, permutations
from math import prod

EXAMPLE = (1, 226, 342, 490, 693, 1000)


def expression(t, r):
    """A single square before clearing the denominators, including the repair."""
    w = [[F(abs(x - y), x + y) for y in t] for x in t]
    h = [max(r, x) for x in t]
    s = [min(r, x) for x in t]

    def q(i, j, k):
        return (r - s[i]) * t[j] + (t[j] - s[j]) * t[k]

    main = extra = 0
    for a, b, c, d, e, f in permutations(range(6)):
        base = 57 * t[b] * t[d] - 24 * t[c] * t[d] - 6 * t[a] * t[b]
        triangle = (8 * t[c] * t[d] + 4 * t[b] * t[c]) * w[a][c] ** 2 * w[b][c] ** 2
        main += (base + triangle) * h[e] * h[f] * w[a][b] ** 2
        main -= 27 * (
            s[a] * s[b] * t[e] * t[f] * w[a][b] ** 2
            + 2 * s[a] * q(b, c, d) * t[f] * w[a][c] * w[b][a]
            + q(a, b, e) * q(c, d, f) * w[a][d] * w[c][b]
        )
        extra += F(27, 8) * t[b] * t[d] * h[e] * h[f] * w[a][b] ** 2 * w[c][d] ** 2
    return main, extra


def clear(t):
    return prod((x + y) ** 2 for x, y in combinations(t, 2))


if __name__ == "__main__":
    old, gain = expression(EXAMPLE, 1)
    assert old < 0 < old + gain
    print("failure", float(old), "repair", float(gain))
