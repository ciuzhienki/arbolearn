"""Conditional means of the bounded anchor under three levels of grouping.

The input lists and paid responses stay fixed. Each function returns a sparse law for the backup only. Preserve the original lists for sampling actions.
"""

import math
import sys
from collections import Counter
from fractions import Fraction
from itertools import chain
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# isort: split
from bounded.label import _read
from gradient import coefficients


def _prefixes(word, counts, bits):
    """Mask labels whose last required occurrence just entered the prefix."""
    seen = Counter()
    mask = 0
    for i in word:
        seen[i] += 1
        if seen[i] == counts[i]:
            mask |= bits[i]
        yield mask


def _pairs(rows, counts, bits):
    weights = Counter()
    for j in range(0, len(rows) - 1, 2):
        word = rows[j] + rows[j + 1]
        # One prefix and one suffix per interior cut.
        masks = Counter(_prefixes(word[:-1], counts, bits))
        masks.update(_prefixes(word[:0:-1], counts, bits))
        for mask, times in masks.items():
            weights[mask] += Fraction(times, len(word) - 1)
    if len(rows) % 2:
        last = Counter(rows[-1])
        weights[sum(bits[i] for i in last if last[i] == counts[i])] += 1
    return weights


def _circle(rows, counts, bits):
    word = tuple(chain.from_iterable(rows))
    n, k = len(word), len(rows)
    limit = n - k + 1
    lengths = [math.comb(n - j - 1, k - 2) for j in range(1, limit + 1)]
    loop = word + word[: limit - 1]
    weights = Counter()
    for j in range(n):
        masks = _prefixes(loop[j : j + limit], counts, bits)
        for mask, w in zip(masks, lengths, strict=True):
            weights[mask] += w
    return weights


def _subsets(rows, counts, bits):
    if len(bits) > 16:
        raise ValueError("exponential histogram reference supports at most 16 labels")
    n, cuts = counts.total(), len(rows) - 1
    total = math.comb(n - 1, cuts)
    sizes = [0]
    for i in bits:
        sizes += [m + counts[i] for m in sizes]
    mass = [
        Fraction(math.comb(n - m, cuts), total * math.comb(m + cuts, cuts))
        if m
        else Fraction(1)
        for m in sizes
    ]
    # Invert P(all these labels are exclusive) to P(exactly this set).
    for bit in bits.values():
        for mask in range(len(mass)):
            if not mask & bit:
                mass[mask] -= mass[mask | bit]
    if min(mass) < 0 or sum(mass) != 1:
        raise ArithmeticError("invalid exclusive set law")
    return {mask: w for mask, w in enumerate(mass) if w}


def _releases(outside, counts, paid, low, high, g, normalizer):
    if len(outside) == 1:
        yield outside[0], 1.0
        return
    tickets = [i for i in outside for _ in range(counts[i])]
    denom = normalizer * (high - low)
    retain = [g * (high - paid[i]) / denom for i in tickets]
    final = math.prod(retain) / len(tickets)
    for i, r, a in zip(tickets, retain, coefficients(retain), strict=True):
        yield i, (1 - r) * a + final


def _mix(groups, prior, low, high, lists, answers):
    rows = tuple(map(tuple, lists))
    paid = _read(prior, low, high, rows, answers)
    if len(paid) == 1:
        return dict.fromkeys(paid, 1.0)
    bits = {i: 1 << j for j, i in enumerate(sorted(paid))}
    counts = Counter(chain.from_iterable(rows))
    weights = groups(rows, counts, bits)
    norm = sum(weights.values())
    total = sum(prior)
    result = dict.fromkeys(bits, 0.0)
    for mask, w in sorted(weights.items()):
        scale = float(w / norm)
        known = [i for i in bits if not mask & bits[i]]
        a = sum(prior[i] * paid[i] for i in known)
        pilot = 1.0
        if mask:
            outside = [i for i in bits if mask & bits[i]]
            b = sum(prior[i] for i in known)
            d = total - b
            g = d * high + b * low
            pilot = 0.0
            for i, share in _releases(
                outside, counts, paid, low, high, g, a + d * high
            ):
                num = g * paid[i]
                den = high * (a + d * paid[i])
                result[i] += scale * share * (num / den)
                pilot += share * ((den - num) / den)
        for i in known:
            result[i] += scale * pilot * (prior[i] * paid[i] / a)
    if min(result.values()) < 0 or abs(math.fsum(result.values()) - 1) > 1e-11:
        raise ArithmeticError("invalid backup law")
    return result


def paired(prior, low, high, lists, answers):
    """Average the cuts inside adjacent pairs. Keep any final unpaired list."""
    return _mix(_pairs, prior, low, high, lists, answers)


def cyclic(prior, low, high, lists, answers):
    """Keep circular order and average every start and positive composition."""
    return _mix(_circle, prior, low, high, lists, answers)


def histogram(prior, low, high, lists, answers):
    """Average all groupings on small menus with at most 16 distinct paid labels."""
    return _mix(_subsets, prior, low, high, lists, answers)
