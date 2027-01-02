"""Exact degree moments for all suffixes using one acceptance flag per position."""
# usage: python3 -BS overlap.py

from fractions import Fraction as F
from itertools import combinations, product


def require(test, reason):
    if not test:
        raise ValueError(reason)


def settings():
    for s in [F(1, 50), F(1, 3), F(1, 2), F(4, 5), F(9999, 10000)]:
        for accept in [F(0), F(1, 5), F(1, 2), F(4, 5), F(1)]:
            yield s, s + (1 - s) * accept


def moments(s, a):
    """E[T], E[D], Var[C]. T is the sum of squared weights, D half the degree norm squared."""
    v = 1 - s
    q = (1 - a) / v
    z = v * q * q
    t = a * a / (v * (1 - z))
    d = t + a * a * q / (1 - z) ** 2
    b = s / (v * (1 - z))
    require(0 <= q <= 1 and 0 < t <= d <= 1 / v and 0 < b <= 1 / v, "moment range")
    slack = q * v * (1 - q) * (1 - z * v + q * v * (1 - q))
    require((1 - v * d) * (1 - z) ** 2 == slack, "degree bound")
    return t, d, b


def check_recursion(s, a):
    v = 1 - s
    q = (1 - a) / v
    t, d, b = moments(s, a)
    # Condition on the first proposal being nonterminal. Scale every later
    # coefficient by q. The first edge meets all outgoing edges up through
    # the first successful position in that suffix, inclusive.
    w = a / v
    c = v * w / (1 - v * q)
    reach = v * w / (1 - v * q * q)
    require(c == 1, "mean mass")
    require(
        b + c * c == v * (w * w + 2 * w * q * c + q * q * (b + c * c)), "mass variance"
    )
    require(t == v * (w * w + q * q * t), "sum of squares")
    require(d == v * (w * w + q * q * d + w * q * reach), "shared endpoint recursion")
    if s < a < 1:
        require(d > v * (w * w + q * q * d), "failed to detect missing overlap")


def enumerate_coins(n, s, a):
    v = 1 - s
    q = (1 - a) / v
    weights = [a / v * q**i for i in range(n - 1)]
    terms = [F(0)] * 4
    for flags in product((False, True), repeat=max(0, n - 2)):
        success = sum(flags)
        mass = (1 - q) ** success * q ** (len(flags) - success)
        if not mass:
            continue
        deg = [F(0)] * n
        edge = F(0)
        hit = (*flags, True)
        for i, w in enumerate(weights):
            j = hit.index(True, i) + 1
            deg[i] += w
            deg[j] += w
            edge += w * w
        terms[0] += mass
        terms[1] += mass * sum(deg) / 2
        terms[2] += mass * edge
        terms[3] += mass * sum(z * z for z in deg) / 2
    t = sum(w * w for w in weights)
    share = sum(
        weights[i] * weights[j] * q ** (j - i - 1)
        for i, j in combinations(range(n - 1), 2)
    )
    require(terms == [1, sum(weights), t, t + share], "flags and closed form disagree")
    return terms


def main():
    count = 0
    for s, a in settings():
        check_recursion(s, a)
        for n in range(1, 12):
            enumerate_coins(n, s, a)
            count += 1
        print(s, a, *moments(s, a))
    print("finite lengths", count)


if __name__ == "__main__":
    main()
