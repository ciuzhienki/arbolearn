"""Make one supported correction using the baseline's cached successor values."""

import math
from itertools import product
from statistics import fmean
from time import perf_counter_ns

from worker import p, require

WINDOWS = (1, 2, 3, 4, 6, 8, 12)
NAMES = tuple(f"last{n}" for n in WINDOWS) + ("old25", "old50")
FIXED = ("F", *(f"{name}_{z}" for name, z in product(NAMES, range(3))))
ONE = tuple(f"{name}_1" for name in NAMES)
TABLES = tuple("table_" + name for name in NAMES)


def combine(blocks):
    return [
        tuple(map(sum, zip(*rows, strict=True))) for rows in zip(*blocks, strict=True)
    ]


def cache(scores):
    require(
        len(scores) == 90 and all(map(math.isfinite, scores)), "network predictions"
    )
    actions = bytes(max(range(3), key=lambda a: scores[3 * i + a]) for i in range(30))
    return actions, [scores[3 * i + a] for i, a in enumerate(actions)]


def statistics(sums, n, values):
    require(n > 1 and len(sums) == 90, "sample size")
    result = []
    for k, (r, r2, high, cross) in enumerate(sums):
        i = k // 3
        j = i // 2 * 2 + 2
        low = delta = 0.0
        if i % 6 < 4:
            low = 0.95 * values[j]
            delta = 0.95 * (values[j + 1] - values[j])
        center = (r + delta * high) / n
        square = r2 + 2 * delta * cross + delta * delta * high
        variance = (square - n * center * center) / (n * (n - 1))
        require(
            0 <= high <= n
            and variance >= -1e-12
            and math.isfinite(center + low + variance),
            "invalid moments",
        )
        result.append((center + low, max(0.0, variance), r / n, high / n))
    return result


def weights(old, new, seen):
    coefficients = []
    for k in range(0, 90, 18):
        indices = [j for j in range(k, k + 18) if seen[j]]
        d = sum((old[j][0] - new[j][0]) ** 2 for j in indices)
        variance = sum(new[j][1] for j in indices)
        coefficients.append(min(0.75, variance / d) if d > 0 else 0.75)
    return coefficients


def shrink(old, new, w):
    result = []
    for k, (a, b) in enumerate(zip(old, new, strict=True)):
        u = w[k // 18]
        v = 1 - u
        result.append(
            (
                u * a[0] + v * b[0],
                u * u * a[1] + v * v * b[1],
                u * a[2] + v * b[2],
                u * a[3] + v * b[3],
            )
        )
    return result


def correct(f, rows, seen, z):
    actions = bytearray(f)
    for i, a in enumerate(f):
        k = 3 * i + a
        if not seen[k]:
            continue
        winner = max(
            (j for j in range(3 * i, 3 * i + 3) if seen[j]), key=lambda j: rows[j][0]
        )
        advantage = rows[winner][0] - rows[k][0]
        if advantage > z * math.sqrt(rows[winner][1] + rows[k][1]) + p.EPS:
            actions[i] = winner % 3
    return bytes(actions)


def complete(rows, seen):
    result = []
    for k, (_, _, r, h) in enumerate(rows):
        if seen[k]:
            result.append((r, h))
            continue
        anchors = [j for j in range(k % 18, 90, 18) if seen[j]]
        require(len(anchors) >= 3, "unsupported table column")
        lo = max((j for j in anchors if j < k), default=anchors[0])
        hi = min((j for j in anchors if j > k), default=anchors[-1])
        w = 0.0 if hi == lo else (k - lo) / (hi - lo)
        result.append(
            tuple(rows[lo][j] + w * (rows[hi][j] - rows[lo][j]) for j in (2, 3))
        )
    return result


def plan(rows, seen):
    table = complete(rows, seen)
    values = [0.0] * 32
    policy = bytearray(30)
    for i in reversed(range(30)):
        j = i // 2 * 2 + 2
        best = -math.inf
        for a in range(3):
            r, h = table[3 * i + a]
            if i % 6 < 4:
                r += 0.95 * (values[j] + h * (values[j + 1] - values[j]))
            if r > best:
                policy[i], best = a, r
        values[i] = best
    return bytes(policy)


def evaluate(blocks, scores, seen):
    start = perf_counter_ns()
    size = len(blocks)
    require(size in (12, 24), "budget")
    quarter = size // 4
    f, v = cache(scores)
    old = statistics(combine(blocks[:-quarter]), 28 * (size - quarter), v)
    new = statistics(combine(blocks[-quarter:]), 28 * quarter, v)
    w = weights(old, new, seen)
    active = shrink(old, new, w)
    chosen = correct(f, active, seen, 1)
    elapsed = perf_counter_ns() - start
    policies = {"F": f, "R": chosen, "R0": correct(f, active, seen, 0)}
    counts = (
        fmean(w),
        sum(not seen[i * 3 + a] for i, a in enumerate(f)),
        sum(a != b for a, b in zip(chosen, f, strict=True)),
    )
    alternatives = [
        statistics(combine(blocks[-b:]), 28 * b, v)
        for b in (n * size // 12 for n in WINDOWS)
    ]
    for prior in (0.25, 0.5):
        alternatives.append(shrink(old, new, [prior] * 5))
    for name, rows in zip(NAMES, alternatives, strict=True):
        for z in range(3):
            policies[f"{name}_{z}"] = correct(f, rows, seen, z)
        policies["table_" + name] = plan(rows, seen)
    return policies, counts, elapsed
