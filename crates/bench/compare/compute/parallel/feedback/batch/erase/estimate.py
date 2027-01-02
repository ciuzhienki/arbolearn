"""Recover crossed expectations using only counts, order, paid scores, and bounds."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations

from cuts import fill, gaps
from terminal import moments, ordered


def combine(total, c, k, lo, hi, sequence, m, x, split=None):
    """Condition on discovery order. The prefix length and multiplicities are latent."""
    probability = F(0)
    combined = defaultdict(F)
    upper = min(k, len(sequence))
    for r in range(1, upper + 1):
        if hi == lo and r != len(sequence):
            continue
        start = tuple(sorted(sequence[:r]))
        suffix = tuple(sequence[r:])
        chance = ordered(total, c, k, sequence[:r])
        if split is None:
            heads = moments(total, c, k, start)
            rest, raw = gaps(total, c, lo, hi, k, start, suffix, m, x)
            weights = fill(raw, sequence, heads)
        else:
            rest, weights = split(start, suffix)
        mass = chance * rest
        probability += mass
        for pair, v in weights.items():
            combined[pair] += mass * v
    return probability, {pair: v / probability for pair, v in combined.items()}


def unordered(total, c, k, lo, hi, m, x):
    """Small-set reference with inclusion and exclusion, using no proxy baseline."""
    chance = F(0)
    joined = defaultdict(F)
    for n in range(1, len(c) + 1):
        for subset in combinations(c, n):
            mass = sum(c[i] for i in subset)
            unseen = total - mass
            probability = F(lo * mass, hi * unseen + lo * mass) ** k
            weight = (-1) ** (len(c) - n) * probability
            chance += weight

            def role(f, subset=subset, unseen=unseen, mass=mass):
                z = hi * unseen + sum(c[i] * f[i] for i in subset)
                return {
                    i: F(c[i] * (hi * unseen + mass * f[i]), mass * z) for i in subset
                }

            a = role(m)
            b = role(x)
            for i in subset:
                for j in subset:
                    joined[i, j] += weight * k * (k - 1) * a[i] * b[j]
    return chance, {ij: r / chance for ij, r in joined.items()}


def update(k, pairs, m, x):
    gradient = dict.fromkeys(m, F(0))
    for (i, j), prob in pairs.items():
        if i >= j:
            continue
        a = m[i] * x[j]
        b = m[j] * x[i]
        z = (prob + pairs[j, i]) * F(a - b, (a + b) * k * (k - 1))
        gradient[i] += z
        gradient[j] -= z
    return gradient
