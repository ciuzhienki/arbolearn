"""Exact signed updates, including the conditional minimum label error."""
# usage: python3 -BS sparse.py

import sys
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from itertools import (
    chain,
    combinations_with_replacement,
    pairwise,
    permutations,
    product,
)
from math import floor
from pathlib import Path

from joint import check, closed, extra, support, verify

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from absorb import target
from scan import paired
from verify import examples, l2


def race(left, right):
    """Actual success weights per trip through the four-product loop."""
    a, b = left
    c, d = right
    weights = [F(abs(a - b), a + b), F(abs(c - d), c + d)]
    if not all(weights):
        return [int(bool(w)) for w in weights], 0
    terms = list(product((abs(a - b),), right)) + list(product((abs(c - d),), left))
    width = max(x.bit_length() + y.bit_length() for x, y in terms)
    win = [F(0), F(0)]
    for i, (x, y) in enumerate(terms):
        j, k = x.bit_length(), y.bit_length()
        p = F(1, 4 << (width - j - k)) * F(x, 1 << j) * F(y, 1 << k)
        win[i // 2] += p
    check(sum(win) >= F(1, 16), "small success probability")
    chances = [p / sum(win) for p in win]
    check(chances == [w / sum(weights) for w in weights], "race bias")
    return chances, 1 / sum(win)


def two(case):
    counts, _, _, _, m, x = case
    joint = closed(case)
    second, longest = 0, 0
    mean = [F(0)] * len(m)
    for ((i, j), first), ((k, l), other) in product(joint.items(), repeat=2):
        edges = [(i, l), (k, j)]
        raw = [(m[a] * x[b], x[a] * m[b]) for a, b in edges]
        probs, trials = race(*raw)
        longest = max(trials, longest)
        mass = sum(F(abs(a - b), a + b) for a, b in raw) / 2
        for (p, q), (a, b), chance in zip(edges, raw, probs, strict=True):
            if chance:
                check(a != b and p != q, "inactive edge")
                weight = first * other * chance
                value = weight * mass * (1 if a > b else -1)
                mean[p] += value
                mean[q] -= value
                second += weight * 2 * mass**2
    check(tuple(mean) == target(counts, m, x), "wrong gradient")
    return second - l2(mean), longest


def sign(b, h):
    """Average over all possible offsets on one sign, including saturated entries."""
    if len(b) <= h:
        return l2(b), 0
    ordered = sorted(b, reverse=True)
    heavy = 0
    while True:
        level = sum(ordered[heavy:]) / (h - heavy)
        if ordered[heavy] < level:
            break
        heavy += 1
    ends = []
    stop = F(0)
    for v in ordered[heavy:]:
        stop += v / level
        ends.append(stop)
    check(stop == h - heavy, "inclusion probabilities")
    cuts = sorted({F(0), F(1)} | {e - floor(e) for e in ends})
    mean = [F(0)] * len(ordered)
    moment = 0
    for start, end in pairwise(cuts):
        selected = ordered[:heavy] + [F(0)] * len(ends)
        for j in range(h - heavy):
            pos = heavy + bisect_right(ends, j + (start + end) / 2)
            check(not selected[pos], "duplicate light draw")
            selected[pos] = level
        check(sum(selected) == sum(b), "sign total")
        check(sum(v > 0 for v in selected) == h, "sign count")
        for j, value in enumerate(selected):
            mean[j] += (end - start) * value
        moment += (end - start) * l2(selected)
    check(mean == ordered, "conditional bias")
    optimum = l2(ordered[:heavy]) + (h - heavy) * level**2
    check(moment == optimum, "sign risk")
    return moment, heavy


def records(available, k):
    """A terminal histogram followed by discoveries assigned to ordered lists."""
    for ends in combinations_with_replacement(available, k):
        unseen = sorted(set(available) - set(ends))
        for n in range(len(unseen) + 1):
            for order in permutations(unseen, n):
                for cuts in combinations_with_replacement(range(n + 1), k - 1):
                    blocks = tuple(
                        order[a:b] for a, b in zip((0, *cuts), (*cuts, n), strict=True)
                    )
                    yield ends, blocks


def conditional(case, risk, stats):
    counts, k, lo, hi, m, x = case
    expected = target(counts, m, x)
    total = full = compressed = 0
    mean = [F(0)] * len(m)
    for record in records(support(counts), k):
        ends, blocks = record
        paid = sorted(set(ends).union(*blocks))
        if lo == hi and any(blocks):
            continue
        c, u, v = [{i: seq[i] for i in paid} for seq in (counts, m, x)]
        chance, _, gradient = paired(sum(counts), c, lo, hi, record, u, v)
        total += chance
        check(chance > 0 and sum(gradient.values()) == 0, "record")
        for i, g in gradient.items():
            mean[i] += chance * g
        stats["histograms"] += 1
        norm = l2(gradient.values())
        cost = 0
        for direction in (1, -1):
            part = [g * direction for g in gradient.values() if g * direction > 0]
            second, kept = sign(part, k // 2)
            cost += second
            stats["heavy slots"] += kept
        check(cost >= norm, "lower than deterministic risk")
        stats["compressed records"] += cost > norm
        full += chance * norm
        compressed += chance * cost
    check(total == 1 and tuple(mean) == expected, "conditional mean")
    det = full - l2(mean)
    saved = compressed - l2(mean)
    raw = 2 * risk / k
    check(0 <= det <= saved <= raw, ("risk order", case, det, saved, raw))
    stats["even menus"] += 1
    stats["raw positive"] += raw > 0
    stats["strict saving"] += saved < raw
    stats["compression cost"] += det < saved


def main():
    stats = Counter()
    slowest = 0
    for case in chain(examples(), extra()):
        blocks, entries, pairs = verify(case)
        stats["menus"] += 1
        stats["blocks"] += blocks
        stats["joint masses"] += entries
        stats["two lists"] += pairs
        risk, trials = two(case)
        slowest = max(slowest, trials)
        if case[1] % 2 == 0:
            conditional(case, risk, stats)
    for key, value in stats.items():
        print(key, value)
    print("largest expected race trials", slowest)


if __name__ == "__main__":
    main()
