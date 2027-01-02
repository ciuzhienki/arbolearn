"""Exact support, summary, and first-action losses in two orderings of one contract."""
# usage: python3 -BS screen.py

from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from math import prod
from statistics import mean
from typing import NamedTuple

ALL = 255
HALF = F(1, 2)
LOW = F(1, 4)
MASKS = {"none": 0, "pairs": 15, "mixed": 83, "spread": 85, "all": ALL}
SAFE = {"Offer": F(5, 8), "Demand": F(3, 8)}
LAWS = ("Independent", "Shared/Delayed")


# Scoring uses integer worlds, separately from the planner's probability formulas.
def oracle(order, signal):
    def payoff(bits):
        pairs = [(bits >> i) & 3 for i in range(0, 8, 2)]
        return any(x == 3 for x in pairs) if order == "Offer" else all(pairs)

    independent = sum(
        3 ** (8 - (signal ^ bits).bit_count()) for bits in range(256) if payoff(bits)
    )
    limits = [1 + 2 * ((signal >> i) & 1) for i in range(8)]
    shared = sum(
        payoff(sum(1 << i for i, x in enumerate(limits) if u <= x)) for u in range(1, 5)
    )
    first, second = (max, min) if order == "Offer" else (min, max)
    delayed = first(second(limits[i : i + 2]) for i in range(0, 8, 2))
    if shared != delayed:
        raise ArithmeticError("common shock and late disclosure differ")
    return F(independent, 4**8), F(shared, 4)


@cache
def truth(order, mask, seen):
    if mask == ALL:
        return oracle(order, seen)
    bit = (mask + 1) & ~mask
    left = truth(order, mask | bit, seen)
    right = truth(order, mask | bit, seen | bit)
    return tuple((a + b) / 2 for a, b in zip(left, right, strict=True))


@cache
def adaptive(order, mask=0, seen=0):
    """Offline upper bound, conditioning future probes on earlier reports."""
    if mask.bit_count() == 4:
        return tuple(max(SAFE[order], x) for x in truth(order, mask, seen))
    scores = []
    for i in range(8):
        bit = 1 << i
        if mask & bit:
            continue
        low = adaptive(order, mask | bit, seen)
        high = adaptive(order, mask | bit, seen | bit)
        scores.append(tuple((a + b) / 2 for a, b in zip(low, high, strict=True)))
    return tuple(map(max, zip(*scores, strict=True)))


def binary(rows, offer):
    if offer:
        return 1 - prod(1 - prod(row) for row in rows)
    return prod(1 - prod(1 - x for x in row) for row in rows)


def reduce_menu(xs, maximize, method):
    if method == "T":
        return mean(xs)
    if method == "W":
        mid = mean(xs)
        return mean((max if maximize else min)(x, mid) for x in xs)
    return (max if maximize else min)(xs)


def summaries(order, mask, seen):
    offer = order == "Offer"
    ids = [1 << i for i in range(8)]
    high = [F(bool(seen & bit)) if mask & bit else HALF for bit in ids]
    p = [LOW + HALF * x for x in high]
    rows = [p[i : i + 2] for i in range(0, 8, 2)]
    result = {
        "independent": binary(rows, offer),
        "shared": LOW + HALF * binary([high[i : i + 2] for i in range(0, 8, 2)], offer),
    }
    for method in ("T", "W", "M"):
        inner = [reduce_menu(row, not offer, method) for row in rows]
        result[method] = reduce_menu(inner, offer, method)

    # Drop unread columns and rows. The vote variant adds one initial prediction at each level.
    reduced, votes = [], []
    total = 0
    for i in range(0, 8, 2):
        known = [p[j] for j in (i, i + 1) if mask & ids[j]]
        if known:
            x = reduce_menu(known, not offer, "M")
            reduced.append(x)
            n = len(known)
            votes.append((HALF + n * x) / (n + 1))
            total += n + 1
    result["drop"] = reduce_menu(reduced, offer, "M") if reduced else HALF
    result["vote"] = (
        (HALF + total * reduce_menu(votes, offer, "M")) / (1 + total) if votes else HALF
    )
    return result


class Value(NamedTuple):
    full: F
    paid: F
    kept: F
    achieved: F


@cache
def table(order, mask):
    """A score can induce any decision only within the information it preserves."""
    safe = SAFE[order]
    signals = [s for s in range(256) if s & mask == s]
    summaries_by_class = {s: summaries(order, mask, s) for s in signals}
    rows = {}
    for index, law in enumerate(LAWS):
        full = mean(max(safe, truth(order, ALL, s)[index]) for s in range(256))
        target = [truth(order, mask, s)[index] for s in signals]
        zero = max(safe, mean(target))
        paid = mean(max(safe, q) for q in target)
        rows[law, "Z"] = Value(full, zero, zero, zero)
        for name in summaries_by_class[0]:
            by_score = defaultdict(list)
            gains = []
            for s, q in zip(signals, target, strict=True):
                score = summaries_by_class[s][name]
                by_score[score].append(q)
                gains.append(q if score > safe else safe)
            kept = sum(
                max(sum(group), safe * len(group)) for group in by_score.values()
            ) / len(signals)
            actual = mean(gains)
            rows[law, name] = Value(full, paid, kept, actual)
            if name == "T":
                rows[law, "count"] = Value(full, paid, kept, kept)
    return rows


def main():
    print(
        "order law mask rule probes full paid kept achieved support_loss summary_loss decision_loss gain_vs_Z break_even"
    )
    for order in SAFE:
        for placement, mask in MASKS.items():
            rows = table(order, mask)
            for (law, method), result in rows.items():
                a, b, c, d = result
                zero = rows[law, "Z"].achieved
                cost = 0 if method == "Z" else mask.bit_count()
                print(
                    order,
                    law,
                    placement,
                    method,
                    cost,
                    a,
                    b,
                    c,
                    d,
                    a - b,
                    b - c,
                    c - d,
                    d - zero,
                    (d - zero) / cost if cost else "-",
                )
        print("upper", order, "adaptive4", *adaptive(order))


if __name__ == "__main__":
    main()
