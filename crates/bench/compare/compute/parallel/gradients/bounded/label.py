"""Two nonnegative unbiased alternatives on the same observed actions."""

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

# isort: split
from gradient import coefficients


def _read(prior, low, high, lists, answers):
    if type(low) is not int or type(high) is not int or not 0 < low < high:
        raise ValueError("strict multiplier bounds")
    if not prior or any(type(p) is not int or p <= 0 for p in prior):
        raise ValueError("positive prior")
    if len(lists) < 2 or not all(lists):
        raise ValueError("independent nonempty lists")
    paid = {}
    for row in lists:
        for i in row:
            if type(i) is not int or not 0 <= i < len(prior):
                raise ValueError("ticket outside menu")
            if i not in paid:
                m = answers[i]
                if type(m) is not int or not low <= m <= high:
                    raise ValueError("invalid multiplier")
                paid[i] = m
    return paid


def anchor(prior, low, high, lists, answers):
    """Average over the known pilot actions before handling the remaining tickets."""
    paid = _read(prior, low, high, lists, answers)
    result = dict.fromkeys(paid, 0.0)
    total = sum(prior)
    for h, row in enumerate(lists):
        known = sorted({i for k, other in enumerate(lists) if k != h for i in other})
        seen = set(known)
        b = sum(prior[i] for i in known)
        d = total - b
        a = sum(prior[i] * paid[i] for i in known)
        g = d * high + b * low
        tail = [i for i in row if i not in seen]
        pilot = 1.0
        if tail:
            retain = [
                g * (high - paid[i]) / ((a + d * high) * (high - low)) for i in tail
            ]
            common = math.prod(retain) / len(tail)
            pilot = 0.0
            for i, r, w in zip(tail, retain, coefficients(retain), strict=True):
                release = (1 - r) * w + common
                den = high * (a + d * paid[i])
                num = g * paid[i]
                result[i] += release * (num / den)
                pilot += release * ((den - num) / den)
        for i in known:
            result[i] += pilot * (prior[i] * paid[i] / a)
    return {i: v / len(lists) for i, v in result.items()}


def _success(f, k):
    """Condition on total length and unordered occurrences. Return one mass per ticket."""
    n = len(f)
    stop, carry = [0.0], [0.0]
    live = 1.0
    for j in range(n - k + 1):
        next_live = live * (n - k - j) / (n - j - 1)
        stop.append((live - next_live) / (j + 1))
        carry.append(next_live / (j + 1))
        live = next_live
    # The reverse sweep gives leave-one-out subset means divided by n.
    degree = len(carry) - 1
    means = [[1.0]]
    for t, x in enumerate(f[:-1], 1):
        prev = means[-1]
        row = [1.0]
        for j in range(1, min(degree, t) + 1):
            same = (t - j) * prev[j] if j < t else 0.0
            row.append((same + j * x * prev[j - 1]) / t)
        means.append(row)
    mass = [0.0] * n
    for t in range(n, 0, -1):
        x = f[t - 1]
        prev = means[t - 1]
        value = 0.0
        for j in range(1, min(degree, t) + 1):
            scale = j / t
            ds, dc = stop[j] * scale, carry[j] * scale
            value += prev[j - 1] * (ds + (1 - x) * dc)
            same = (t - j + 1) / t
            stop[j - 1] = same * stop[j - 1] + ds * x
            carry[j - 1] = same * carry[j - 1] + dc * x
        if t > degree:
            stop[degree] *= (t - degree) / t
            carry[degree] *= (t - degree) / t
        mass[t - 1] = value
    return mass


def pooled(prior, low, high, lists, answers):
    """Integrate all orders and placements of the original stops, preserving repeats."""
    paid = _read(prior, low, high, lists, answers)
    labels = [i for row in lists for i in row]
    f = [(high - paid[i]) / (high - low) for i in labels]
    result = dict.fromkeys(paid, 0.0)
    for i, v in zip(labels, _success(f, len(lists)), strict=True):
        result[i] += v
    return result


def backup(plan, prior, low, high, replies):
    """Reuse an unchanged draw plan. Each paid response is (multiplier, score)."""
    if (
        tuple(x * low for x in prior) != plan.lo
        or tuple(x * high for x in prior) != plan.hi
    ):
        raise ValueError("plan needs common multiplier bounds")
    need = tuple(sorted({i for row in plan.lists for i in row}))
    if need != plan.needs:
        raise ValueError("invalid paid set")
    paid = {i: replies[i] for i in need}
    if any(not -1 <= q <= 1 for _, q in paid.values()):
        raise ValueError("expected scores in [-1,1]")
    law = anchor(prior, low, high, plan.lists, {i: m for i, (m, _) in paid.items()})
    total = math.fsum(law.values())
    if abs(total - 1) > 1e-11 or min(law.values()) < 0:
        raise ArithmeticError("invalid distribution")
    # The same rounded sum is used as denominator even for constant endpoints.
    value = math.fsum(w * paid[i][1] for i, w in law.items()) / total
    if not -1 <= value <= 1:
        raise ArithmeticError("payoff outside the score range")
    return law, value
