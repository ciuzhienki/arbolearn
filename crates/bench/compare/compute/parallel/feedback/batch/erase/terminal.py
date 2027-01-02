"""Positive recurrences for the terminal support, order, and two distinguished slots."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import comb


def complete(weights, degree):
    # Row r,n sums all products of n factors chosen weakly increasingly from r onward.
    suffix = [[F(1)] + [F(0)] * degree for _ in range(len(weights) + 1)]
    for r in reversed(range(len(weights))):
        for n in range(1, degree + 1):
            suffix[r][n] = suffix[r + 1][n] + weights[r] * suffix[r][n - 1]
    return suffix


def ordered(total, counts, k, begin):
    """First K iid draws discover this particular sequence and nothing else."""
    prob = F(1)
    seen = F(0)
    weights = []
    for i in begin:
        p = F(counts[i], total)
        prob *= p
        seen += p
        weights.append(seen)
    return prob * complete(weights, k - len(begin))[0][-1]


def covered(total, counts, k, initial, forced=()):
    """First slots are fixed. Every label must occur, including any in the suffix."""
    r = k - len(forced)
    a = [F(1)] + [F(0)] * r
    for label in initial:
        p = F(counts[label], total)
        first = int(label not in forced)
        out = [F(0)] * (r + 1)
        power = F(1)
        for copies in range(r + 1):
            if copies >= first:
                for j in range(r + 1 - copies):
                    out[j + copies] += comb(j + copies, copies) * a[j] * power
            power *= p
        a = out
    w = a[-1]
    for label in forced:
        w *= F(counts[label], total)
    return w


def moments(total, counts, k, initial):
    prob = covered(total, counts, k, initial)
    one = {i: covered(total, counts, k, initial, (i,)) / prob for i in initial}
    both = {
        (i, j): covered(total, counts, k, initial, (i, j)) / prob
        for i, j in product(initial, repeat=2)
    }
    return prob, one, both


def histogram(total, counts, ends):
    k = len(ends)
    freq = Counter(ends)
    n = k
    p = F(1)
    for i, copies in freq.items():
        p *= comb(n, copies) * F(counts[i], total) ** copies
        n -= copies
    one = {i: F(n, k) for i, n in freq.items()}
    both = {
        (i, j): one[i] * F(freq[j] - (i == j), k - 1)
        for i, j in product(freq, repeat=2)
    }
    return p, one, both
