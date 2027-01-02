"""Cross-check every value using an exact design matrix and signed successor masses."""

import hashlib
from collections import defaultdict
from fractions import Fraction
from functools import cache
from math import fsum, isfinite
from operator import mul
from typing import NamedTuple

from world import METHODS, RECORD, TASKS, jobs, require, score, text


def point(c, s):
    x = c // 4 - 1
    y = Fraction(2 * (c % 4), 3) - 1
    t = Fraction(2 * s, 3) - 1
    return 1, x, y, t, x * y, x * t, y * t, t * t


def dot(x, y):
    return fsum(map(mul, x, y))


@cache
def design(train, reps):
    """Solve (I + X'X) Z = X' by rational elimination, combining identical rows."""
    rows = [point(c, s) for c in train for s in range(4)]
    columns = list(zip(*rows, strict=True))
    matrix = []
    for i, row in enumerate(columns):
        left = [
            Fraction(i == j, reps) + sum(map(mul, row, col))
            for j, col in enumerate(columns)
        ]
        matrix.append(left + list(row))
    for i in range(8):
        pivot = matrix[i][i]
        require(pivot > 0, "ridge pivot")
        matrix[i] = [v / pivot for v in matrix[i]]
        for j in range(8):
            if i != j:
                scale = matrix[j][i]
                matrix[j] = [
                    a - scale * b for a, b in zip(matrix[j], matrix[i], strict=True)
                ]
    rhs = tuple(zip(*(r[8:] for r in matrix), strict=True))
    return tuple(
        tuple(float(sum(map(mul, point(c, s), w))) for w in rhs)
        for c in range(12)
        for s in range(4)
    )


@cache
def pool(train, method, c):
    if method == "P":
        return tuple(range(len(train)))
    count = int(method[1]) if c not in train else 1
    x, y = point(c, 0)[1:3]
    ds = [(x - i) ** 2 + (y - j) ** 2 for i, j in (point(k, 0)[1:3] for k in train)]
    return tuple(i for i, d in enumerate(ds) if d <= sorted(ds)[count - 1])


def sufficient(data, n):
    """Group a stage-action block in the observed status order."""
    rows = []
    for j in range(0, len(data), 8):
        y = data[j : j + 2 * n]
        labels = y[1::2]
        rows.append((sum(y[::2]) / (8 * n), *(labels.count(k) / n for k in range(5))))
    return rows


def clipped(q):
    return min(1.0, max(0.0, q))


def predict(method, train, n, stats, future):
    if method == "R":
        # Sparse indicator columns keep both context and next status, even when the query differs.
        rewards = [row[0] for row in stats]
        columns = defaultdict(list)
        for i, row in enumerate(stats):
            for j, mass in enumerate(row[1:5]):
                if mass:
                    columns[train[i // 4], j].append((i, mass))
        out = []
        for weights in design(train, n):
            continuation = fsum(
                future[c][j] * fsum(weights[i] * mass for i, mass in entries)
                for (c, j), entries in columns.items()
            )
            out.append(clipped(dot(weights, rewards) + continuation))
        return out
    if method == "M":
        columns = tuple(zip(*stats, strict=True))
        out = []
        for i, w in enumerate(design(train, n)):
            reward, *mass = (dot(w, v) for v in columns)
            positive = [max(0.0, v) for v in mass]
            out.append(
                clipped(
                    clipped(reward)
                    + dot(positive, future[i // 4]) / (fsum(positive) or 1.0)
                )
            )
        return out
    out = []
    for c in range(12):
        groups = ("K1", "P") if method == "S" else (method,)
        sets = tuple(pool(train, key, c) for key in groups)
        for s in range(4):
            terms = []
            for indices in sets:
                terms.append(
                    fsum(
                        stats[4 * j + s][0] + dot(stats[4 * j + s][1:], future[c])
                        for j in indices
                    )
                    / len(indices)
                )
            out.append(clipped(fsum(terms) / len(sets)))
    return out


def check(method, train, n, blocks, actual, policy):
    future = [(0.0,) * 5] * 12
    deviations = []
    for h in reversed(range(4)):
        actions = [
            predict(method, train, n, blocks[2 * (3 - h) + a], future) for a in range(2)
        ]
        next_values = []
        for i, (a, b) in enumerate(zip(*actions, strict=True)):
            x, y = actual[h * 96 + i], actual[h * 96 + 48 + i]
            require(0 <= x <= 1 and 0 <= y <= 1, "score bounds")
            deviations.extend((abs(a - x), abs(b - y)))
            k = policy[h * 48 + i]
            require(
                k == (b - a > 1e-10) == (y - x > 1e-10),
                f"decision mismatch {h} {i} {method}",
            )
            next_values.append(max(a, b))
        future = [(*next_values[i : i + 4], 0.0) for i in range(0, 48, 4)]
    require(max(deviations) < 2e-11, f"score mismatch {method}")
    return max(deviations)


class Result(NamedTuple):
    job: object
    test: float
    seen: float
    starts: tuple
    clocks: tuple


def inspect(name, seed, samples, output):
    """Recreate the samples and all fitted Q tables, then score the archived actions."""
    groups = defaultdict(list)
    digest = hashlib.sha256()
    digest.update(samples)
    case = offset = counter = 0
    worst = 0.0
    for job, raw in jobs(name, seed):
        require(samples[case : case + len(raw)] == raw, "input mismatch")
        case += len(raw)
        block = 32 * len(job.train)
        for n in (1, 4):
            counts = [
                sufficient(raw[i : i + block], n) for i in range(2, len(raw), block)
            ]
            for index in range(len(METHODS)):
                record = RECORD.unpack_from(output, offset)
                digest.update(output[offset : offset + RECORD.size - 24])
                offset += RECORD.size
                require(record[0] == (counter + index) % len(METHODS), "rotation")
                method = METHODS[record[0]]
                clocks = record[-3:]
                require(all(0 <= t < 10**12 for t in clocks), "worker clocks")
                policy = record[-4]
                worst = max(
                    worst, check(method, job.train, n, counts, record[1:-4], policy)
                )
                kind = (
                    (("refit", 1),) if job.shift else (("original", 0), ("transfer", 1))
                )
                for phase, z in kind if name == "screen" else ((name, 0),):
                    row = Result(job, *score(job, z, policy), clocks)
                    require(isfinite(row.test), "policy score")
                    groups[phase, job.task, n, method].append(row)
            counter += 1
    require(offset == len(output) and case == len(samples), "trailing bytes")
    return groups, digest.hexdigest(), worst


def select(groups):
    out = [("task", "repeats", "T", "C")]
    for task in TASKS:
        for n in (1, 4):
            values = {}
            for m in METHODS[1:]:
                rows = groups["develop", task, n, m]
                values[m] = fsum(v.test for v in rows) / len(rows)

            def best(candidates, values=values):
                high = max(values[k] for k in candidates)
                return next(k for k in candidates if high - values[k] <= 1e-10)

            out.append((task, n, best(METHODS[1:-1]), best(METHODS[1:])))
    return text(out)
