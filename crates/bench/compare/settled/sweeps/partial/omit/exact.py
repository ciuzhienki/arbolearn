"""Sum exact binary decisions over random menus and complete or partial rounds."""

import csv
import sys
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb

W = 8


def menus(r):
    seen = Counter()
    for actions in product((False, True), repeat=W):
        # The first slot per arm and coverage class dominates its aliases.
        seen[tuple(dict.fromkeys((risk, i < r) for i, risk in enumerate(actions)))] += 1
    assert sum(seen.values()) == 2**W
    return seen


def decisions(k, x, y, r, menu, safe, p):
    voters = range(len(menu))
    truth = [10 * p if risk else safe for risk, _ in menu]

    def amt(a, b):
        return [
            F(10 * (a + y * extra), b + extra) if risk else safe for risk, extra in menu
        ]

    def best(z):
        return max(voters, key=z.__getitem__)

    old = [F(10 * x, k) if risk else safe for risk, _ in menu]
    values = amt(x, k)
    votes = [0] * len(menu)
    for t, n in [(1, x), (0, k - x)]:
        if n:
            votes[best(amt(x - t, k - 1))] += n
    c = best(old)
    if r:
        votes[c] += 1
    assert sum(votes) == k + bool(r)
    v = max(voters, key=lambda i: (menu[i][1], values[i]))
    m = best(values)
    l = max(voters, key=lambda i: (votes[i], values[i]))
    u = F(sum(t * w for t, w in zip(truth, votes)), sum(votes))
    return truth[m], truth[c], truth[v], truth[l], u


def shared(k, r, safe, p=F(1, 2)):
    n = 0
    out = [0] * 8
    for menu, a in menus(r).items():
        for x in range(k + 1):
            for y in (0, 1):
                wt = a * comb(k, x) * p ** (x + y) * (1 - p) ** (k + 1 - x - y)
                m, c, v, l, u = decisions(k, x, y, r, menu, safe, p)
                n += wt
                for j, z in enumerate((m, c, v, l, u, l - m, l < m, l > m)):
                    out[j] += wt * z
    assert n == 2**W
    return [F(x, n) for x in out]


def oracle(k, safe):
    # Mixed menus. A tie breaks for the first proposed arm with probability 1/2.
    safe_wins = F(
        sum(
            comb(k, x) * (2 * (10 * x < safe * k) + (10 * x == safe * k))
            for x in range(k + 1)
        ),
        2 ** (k + 1),
    )
    return 5 + (safe - 5) * (F(1, 2**W) + F(2**W - 2, 2**W) * safe_wins)


def sequential(n, safe):
    h = (safe * (n - 1) + 9) // 10
    assert 10 * h > safe * (n - 1) and 10 * (h - 1) < n * safe < 10 * (h + 1)
    # A risky slot with exactly h successes wins a ballot only if the missing draw was a loss.
    # The first such slot gets all b eligible votes. Later risky slots can take some of those still free.
    b = n - h
    low = sum(comb(n, x) for x in range(h))
    pool = Counter({(False, None, n): 1})
    for _ in range(W):
        new = Counter()
        for (allowed, first, free), mass in pool.items():
            # Exclude risk scores above h. They force both rules to choose a risky slot.
            new[allowed, first, free] += mass * low
            new[True, first or "safe", free] += mass * 2**n
            for d in range(max(0, b - n + free), min(b, free) + 1):
                ways = comb(free, d) * comb(n - free, b - d)
                new[allowed, first or "risk", free - d] += mass * ways
        pool = new
    result = Counter()
    for (allowed, first, free), mass in pool.items():
        if not allowed:
            continue
        raw = free == n or safe * n > 10 * h or (safe * n == 10 * h and first == "safe")
        leave = free > b or (free == b and raw)
        result[raw, leave] += mass
    denom = 2 ** ((n + 1) * W)

    def value(p):
        return 5 + (safe - 5) * F(p, denom)

    m = value(result[True, True] + result[True, False])
    l = value(result[True, True] + result[False, True])
    switch = F(result[True, False], denom), F(result[False, True], denom)
    loss, gain = switch if safe > 5 else switch[::-1]
    assert l - m == gain - loss
    # Removing any single round gives the ordinary policy at n-1. These budgets have no tie at n-1.
    small = F(sum(comb(n - 1, x) for x in range(h)), 2**n)
    u = 5 + (safe - 5) * ((F(1, 2) + small) ** W - small**W)
    return m, m, m, l, u, l - m, loss, gain


def main():
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        ["mode", "p", "safe", "k", "r", "M", "D", "V", "L", "U", "L-M", "loss", "gain"]
    )

    def emit(meta, row):
        w.writerow([*meta, *[f"{float(x):.9f}" for x in row]])

    for safe in (6, 4):
        for k in range(2, 18):
            for r in [0, 1, 4, 7] if k in (4, 16) else [0]:
                row = shared(k, r, safe)
                m, d, v, _, u, *_ = row
                assert d == oracle(k, safe)
                if r == 0:
                    assert m == v == d and u == oracle(k - 1, safe)
                else:
                    assert u == (k * shared(k - 1, r, safe)[0] + d) / (k + 1)
                if r == 1:
                    assert v == (safe + 5) / 2
                emit(("Shared", 0.5, safe, k, r), row)
        for k in (4, 5):
            emit(("Sequential", 0.5, safe, k, 0), sequential(k, safe))
    biased = shared(5, 0, 6, F(7, 10))
    assert shared(5, 0, 6)[5] == F(635, 4096)
    assert biased[5] == -F(392049, 2560000)
    emit(("Shared", 0.7, 6, 5, 0), biased)


if __name__ == "__main__":
    main()
