"""Independent reconstruction of a score derivative for each selected menu."""

import math
import struct
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import reduce
from itertools import pairwise
from operator import add

from floats import replay
from jobs import BOUNDS, Stream

# isort: split
from interpret import replies, resolve
from ordered import kernel
from scan import paired


def normal(values):
    total = reduce(add, values)
    return [v / total for v in values]


def exclude(counts, beta, view, seed):
    """Regenerate individual repeated labels, keeping set membership only."""
    slots, ends, limits = view
    lo, hi = BOUNDS[beta]
    area = sum(counts) * hi
    by_label = defaultdict(set)
    for j, i in enumerate(ends):
        by_label[i].add(j)
    known = list(dict.fromkeys(ends))
    rng = Stream(seed)
    for j, limit in enumerate(limits):
        while True:
            if hi > lo:
                while True:
                    r = rng.rank(area) // (hi - lo)
                    for i in known:
                        r -= counts[i]
                        if r < 0:
                            by_label[i].add(j)
                            break
                    else:
                        break
            if len(known) == limit:
                break
            i = slots[len(known)]
            known.append(i)
            by_label[i].add(j)
    return [[i for i, v in by_label.items() if v == {j}] for j in range(4)]


def masses(counts, beta, ids, k):
    lo, hi = BOUNDS[beta]
    total = sum(counts)
    result = []
    for i in ids:
        c = counts[i]
        if k == 0:
            result.append(float(c))
            continue
        hit = float(c * hi) / float(total * lo + c * (hi - lo))
        prob = 0.0
        for _ in range(k):
            prob = hit + (1 - hit) * prob
        assert abs(prob + (1 - hit) ** k - 1) < 2e-15
        result.append(c / prob)
    return result


def raw(name, beta, case, view, seeds):
    counts, _, lo, hi, m, x = case
    ids, ends, limits = view
    couple, other, offset = seeds
    z = [0.0] * len(ids)
    if name in ("Match", "Direct4", "Cross3", "Cross4"):
        rng = Stream(couple)
        pairs = resolve(case, *view, rng)
        if name == "Match":
            for (i, j, w), _, _ in replies(case, ids, pairs, rng):
                v = struct.unpack("<d", struct.pack("<Q", w))[0]
                z[i] += v
                z[j] -= v
            return z
        if name == "Direct4":
            for i, j in pairs:
                z[i] += 0.25
                z[j] -= 0.25
        else:
            for a, (i, _) in enumerate(pairs):
                for b, (_, j) in enumerate(pairs):
                    if a == b or i == j:
                        continue
                    left = m[ids[i]] * x[ids[j]]
                    right = m[ids[j]] * x[ids[i]]
                    w = float(left - right) / (float(left) + float(right)) / 12
                    z[i] += w
                    z[j] -= w
    elif name in ("Mean", "Ordered", "Mean4", "Mean3", "Plain4", "Context4"):
        blocks = tuple(tuple(ids[a:b]) for a, b in pairwise([len(set(ends)), *limits]))
        c, s, t = [{i: row[i] for i in ids} for row in (counts, m, x)]
        _, weights, g = paired(sum(counts), c, lo, hi, (ends, blocks), s, t)
        if name == "Ordered":
            ratios = {i: F(t[i], s[i]) for i in ids}
            g = {i: F(0) for i in ids}
            for (i, j), p in weights.items():
                term = kernel(ratios[i], ratios[j]) * p / 12
                g[i] += term
                g[j] -= term
        z = [float(g[i]) for i in ids]
    else:

        def estimate(k, skip=()):
            w = [
                0 if i in skip else v
                for i, v in zip(ids, masses(counts, beta, ids, k), strict=True)
            ]
            u, pi = [normal([a[j] * w[l] for l, j in enumerate(ids)]) for a in (m, x)]
            if name.startswith("Log"):
                y = [math.log(m[i] / x[i]) for i in ids]
                mean = reduce(add, (v * p for v, p in zip(y, pi, strict=True)))
                return [p * (v - mean) for v, p in zip(y, pi, strict=True)]
            return [p - q for p, q in zip(u, pi, strict=True)]

        z = estimate(4 if name.startswith(("Jack", "Log", "Hajek")) else 0)
        if name == "Jack4":
            z = [4 * y for y in z]
            for skip in exclude(counts, beta, view, other):
                z = [u - 0.75 * v for u, v in zip(z, estimate(3, skip), strict=True)]
        if name == "Stratified":
            rng = Stream(offset)
            result = [0.0] * len(z)
            for k in range(2):
                r = (k + uniform(rng)) * 0.5
                for direction in (1, -1):
                    nonzero = [j for j, v in enumerate(z) if v * direction > 0]
                    if not nonzero:
                        return z
                    total = reduce(add, (z[j] for j in nonzero))
                    rem = r * total
                    for j in nonzero:
                        rem -= z[j]
                        if rem * direction < 0:
                            break
                    result[j] += total * 0.5
            return result
    if name.endswith(("4", "3")):
        split = name.endswith("4")
        data = replay(offset, 2 if split else 3, split, z, Counter())
        return list(struct.unpack(f"<{len(z)}d", data[40:]))
    return z


def uniform(rng):
    return min(((rng.word() >> 11) + 0.5) / 2**53, math.nextafter(1.0, 0.0))
