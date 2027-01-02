"""Positive scans on a partial menu. All probabilities and corrections are rational."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from math import factorial


@dataclass
class Role:
    a: dict
    b: dict
    alpha: list
    reach: list
    before: dict
    mix: dict


def role(total, counts, lo, hi, groups, scores):
    a = {i: counts[i] * (scores[i] - lo) for i in counts}
    b = {i: F(0) for i in counts}
    before = b.copy()
    alpha, reach = [0], [0]
    width = hi - lo
    visible = total * hi - sum(counts[i] * width for i in groups[0])
    hidden = sum(a[i] for i in groups[0])
    chance = F(1)
    for group in groups[1:]:
        z = F(1)
        gaps = []
        for i in group:
            chance *= F(counts[i] * width, visible)
            scale = z / (visible + hidden)
            gaps.append(scale)
            z = scale * visible
            b[i] = z * F(scores[i] - lo, width)
            z *= F(hi - scores[i], width)
            visible -= counts[i] * width
            hidden += a[i]
        chance *= F(total * lo, visible)
        suffix = z / (visible + hidden)
        reach.append(suffix * visible)
        for i, gap in zip(reversed(group), reversed(gaps), strict=True):
            b[i] += a[i] * suffix
            suffix += gap
        alpha.append(suffix)
    return Role(a, b, alpha, reach, before, {}), chance


def sums(groups, first, second):
    prefix = [0] * len(groups)
    for l in range(1, len(groups)):
        prefix[l] = prefix[l - 1] + second.reach[l - 1]
    suffix = v = cross = 0
    for l in reversed(range(len(groups))):
        others = prefix[l] + suffix
        for i in groups[l]:
            first.mix[i] = first.b[i] * others + first.a[i] * v
        cross += first.reach[l] * others
        suffix += second.reach[l]
        v += first.alpha[l] * others
    return cross


def tails(groups, first, second):
    result = [None] * len(groups)
    u = v = z = 0
    for l in reversed(range(len(groups))):
        result[l] = (u, v, z)
        z += first.alpha[l] * v + second.alpha[l] * u
        u += first.alpha[l]
        v += second.alpha[l]
    return result


def weight(f, g, after_f, after_g, args):
    i, j, l, earlier, z, hist, cross = args
    here = f.a[i] * f.alpha[l] if earlier else f.b[i]
    later = g.a[j] * after_g
    return (
        f.before[i] * (g.b[j] + later)
        + here * later
        + f.a[i] * after_f * g.b[j]
        + f.a[i] * g.a[j] * z
        + hist[j] * f.mix[i]
        + hist[i] * g.mix[j]
        + hist[i] * hist[j] * cross
    )


def paired(total, counts, lo, hi, record, m, x, *, replace=False):
    ends, blocks = record
    k = len(ends)
    freq = Counter(ends)
    groups = (tuple(freq), *blocks)
    left, prob = role(total, counts, lo, hi, groups, m)
    right, other = role(total, counts, lo, hi, groups, x)
    if prob != other:
        raise ValueError("score-dependent request")
    prob *= factorial(k)
    hist = {}
    for i in counts:
        hist[i] = F(freq[i], k)
        prob *= F(counts[i], total) ** freq[i] / factorial(freq[i])
    cross = sums(groups, left, right)
    sums(groups, right, left)
    if not replace:
        cross *= F(k, k - 1)
    rest = tails(groups, left, right)
    answer = {i: F(0) for i in counts}
    pairs, old = {}, []
    skip_left = skip_right = 0
    for l, block in enumerate(groups):
        if not block:
            skip_left += left.alpha[l]
            skip_right += right.alpha[l]
            continue
        for i in old:
            left.before[i] += left.a[i] * skip_left
            right.before[i] += right.a[i] * skip_right
        skip_left = skip_right = 0
        u, v, z = rest[l]
        start = len(old)
        for j in block:
            for pos, i in enumerate(old):
                args = i, j, l, pos < start, z, hist, cross
                pairs[i, j] = weight(left, right, u, v, args)
                pairs[j, i] = weight(right, left, v, u, args)
                value = F(x[i] * m[j] - x[j] * m[i], x[i] * m[j] + x[j] * m[i])
                step = value * (pairs[i, j] + pairs[j, i]) / (k * (k - 1))
                answer[i] -= step
                answer[j] += step
            old.append(j)
        for pos, i in enumerate(old):
            for f in (left, right):
                f.before[i] += f.a[i] * f.alpha[l] if pos < start else f.b[i]
    return prob, pairs, answer
