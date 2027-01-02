"""Independent sentinel checks using direct draws, a dense inverse, and exact returns."""

import math
from functools import lru_cache
from statistics import fmean

from site_data import PAIRS, draw, require

SITES = tuple((j + 0.5) / 21 for j in range(21))
TARGETS = tuple((i + 0.5) / 42 for i in range(42))


@lru_cache(maxsize=2048)
def table(family, seed, x):
    u, v, w, z, c, width, positive = (draw(seed, j) for j in range(7))
    h = (
        max(0, min(1, 0.5 + (x - 0.25 - 0.5 * u) / (0.35 + 0.3 * v)))
        if family == "ramp"
        else x / (x + 0.2 + 0.45 * u)
    )
    radius = 0.045 if width < 0.5 else 0.18
    change = (0.12 if positive >= 0.5 else -0.12) * max(
        0, 1 - ((x - c) / radius) ** 2
    ) ** 2
    result = []
    for k in range(18):
        t, s, a = k // 6, k // 3 % 2, k % 3
        if family == "ramp":
            p = (
                0.36
                + 0.15 * s
                - 0.12 * h
                + (0.12 + 0.1 * h + 0.04 * w) * (1 - 0.18 * s) * (0, 1, 1.55)[a]
            )
            r = 0.12 * s - (0, 0.105, 0.205)[a] * (0.8 + 0.4 * z)
            b = 0.7 + 0.1 * t
        else:
            p = (
                0.72
                + 0.1 * s
                + 0.04 * v
                - 0.11 * h
                - (0.07 + 0.1 * h + 0.045 * (1 - s) + 0.03 * w) * a
            )
            b = 0.24 + 0.24 * t + 0.1 * (1 - s)
            r = (0.11 + 0.09 * z) * a - (0.04 + 0.02 * v) * (a == 2) + 0.18 * s - b
        p += change * (a - 1)
        require(0 < p < 1, "bad probability")
        result.append((p, r, b))
    return result


@lru_cache(maxsize=4096)
def observe(family, law, seed, j, n):
    result = []
    for k, (p, r, b) in enumerate(table(family, law, SITES[j])):
        hits = sum(draw(seed, 378 * i + 18 * j + k) < p for i in range(n))
        result.append(
            ((r * (n - hits) + (r + b) * hits) / n, hits / n if k < 12 else 0.0)
        )
    return result


def solve(cells, actions=None, scale=None):
    values = [0.0] * 8
    chosen = [0] * 6
    uncertainty = 0.0
    for i in reversed(range(6)):
        k = i // 2 * 2 + 2
        q = [
            r + 0.95 * ((1 - p) * values[k] + p * values[k + 1])
            for r, p in cells[3 * i : 3 * i + 3]
        ]
        a = max(range(3), key=q.__getitem__) if actions is None else actions[i]
        values[i] = q[a]
        chosen[i] = a
        if scale is not None:
            for b in range(3):
                if b != a:
                    gap = (q[a] - q[b]) / (scale * (b - a))
                    uncertainty += abs(b - a) * math.exp(-0.5 * gap * gap)
    return fmean(values[:6]), bytes(chosen), uncertainty


def inverse(matrix):
    n = len(matrix)
    rows = [list(a) + [float(j == i) for j in range(n)] for i, a in enumerate(matrix)]
    for i in range(n):
        factor = rows[i][i]
        require(factor > 0, "nonpositive pivot")
        q = rows[i] = [value / factor for value in rows[i]]
        for j in range(n):
            if j != i:
                w = rows[j][i]
                rows[j] = [x - w * y for x, y in zip(rows[j], q, strict=True)]
    return [row[n:] for row in rows]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def combine(weights, tables):
    return [
        (dot(weights, r), dot(weights, p))
        for r, p in (zip(*cells, strict=True) for cells in zip(*tables, strict=True))
    ]


def slopes(t):
    return (
        fmean(t[k + 2][0] - t[k][0] for k in range(0, 18, 3)) / 2,
        fmean(t[k + 2][1] - t[k][1] for k in range(0, 12, 3)) / 2,
    )


class Model:
    def __init__(self, family, law, seed, counts):
        self.n = [n for n in counts if n]
        self.xs = [x for x, n in zip(SITES, counts, strict=True) if n]
        self.observations = [
            observe(family, law, seed, j, n) for j, n in enumerate(counts) if n
        ]
        self.base = combine([n / sum(counts) for n in self.n], self.observations)
        r, p = slopes(self.base)
        self.dr, self.dp = zip(
            *[(s - r, t - p) for s, t in map(slopes, self.observations)], strict=True
        )

    def triangular(self, x, length):
        raw = [
            n * max(0, 1 - abs(y - x) / length)
            for n, y in zip(self.n, self.xs, strict=True)
        ]
        if sum(raw) < 1e-12:
            j = min(range(len(self.xs)), key=lambda i: abs(x - self.xs[i]))
            return [float(i == j) for i in range(len(raw))]
        return [w / sum(raw) for w in raw]

    def change(self, weights):
        return dot(weights, self.dr), dot(weights, self.dp)

    def adjust(self, delta):
        r, p = delta
        return [
            (
                a + (i % 3 - 1) * r,
                min(1, max(0, b + (i % 3 - 1) * p)) if i < 12 else 0.0,
            )
            for i, (a, b) in enumerate(self.base)
        ]

    def field(self, points, length, noise):
        def kernel(x, y):
            return (
                16
                + 12 * (x - 0.5) * (y - 0.5)
                + math.exp(-(((x - y) / length) ** 2) / 2)
            )

        k = [
            [
                kernel(x, y) + (noise / self.n[i] if i == j else 0)
                for j, y in enumerate(self.xs)
            ]
            for i, x in enumerate(self.xs)
        ]
        inv = inverse(k)
        rows = [[kernel(x, y) for y in self.xs] for x in points]
        weights = [[dot(row, v) for v in inv] for row in rows]
        variance = (
            [
                [
                    kernel(x, y) - dot(w, line)
                    for y, line in zip(points, rows, strict=True)
                ]
                for x, w in zip(points, weights, strict=True)
            ]
            if points == SITES
            else []
        )
        return [self.change(w) for w in weights], variance

    def policy(self, smooth):
        if smooth == 0:
            return solve(self.base)[1] * 42
        if smooth == 1:
            return b"".join(
                solve(combine(self.triangular(x, 0.18), self.observations))[1]
                for x in TARGETS
            )
        if smooth <= 3:
            deltas = [
                self.change(self.triangular(x, 0.12 if smooth == 2 else 0.18))
                for x in TARGETS
            ]
        else:
            deltas, _ = self.field(
                TARGETS, *((0.075, 16.0) if smooth == 4 else (0.12, 6.0))
            )
        return b"".join(solve(self.adjust(d))[1] for d in deltas)

    def priority(self, mode, counts, batch):
        if mode == 0:
            for j, x in enumerate(SITES):
                r, p = self.change(self.triangular(x, 0.1))
                density = sum(
                    n * max(0, 1 - 0.4 * abs(i - j)) for i, n in enumerate(counts)
                )
                yield (1 + 30 * abs(r + 0.2 * p)) / (1 + density + counts[j])
            return
        ds, var = self.field(SITES, 0.075, 16.0)
        weights = []
        for j, (r, p) in enumerate(ds):
            sigma = math.sqrt(var[j][j])
            if mode == -1:
                weights.append(1.0)
            elif mode == 3:
                weights.append((1 + 50 * abs(r + 0.2 * p)) / sigma)
            else:
                scale = (0.03 if mode == 1 else 0.012) * sigma
                weights.append(
                    (0.1 + solve(self.adjust((r, p)), scale=scale)[2]) / sigma
                )
        for i, row in enumerate(var):
            yield dot(weights, [x * x for x in row]) / (row[i] + 16 / batch)


def allocation(job, budget, arm, name):
    if arm.design < 4 or arm.design == 24:
        return
    law, seed, other, donor, order = job.seeds
    if name == "D":
        law, seed = other, donor
    if name == "X":
        seed = donor
    group = arm.design - 4 if arm.design < 8 else (arm.design - 8) // 4
    mode = -1 if arm.design < 8 else (arm.design - 8) % 4
    batch = budget // 28 * (2 - group % 2)
    counts = [n - arm.picks.count(j) * batch for j, n in enumerate(arm.counts)]
    for actual in arm.picks:
        model = Model(job.family, law, seed, counts)
        scores = list(model.priority(mode, counts, batch))
        best = max(scores)
        choice = max(
            (j for j, v in enumerate(scores) if best - v <= 1e-10),
            key=lambda j: draw(order, j),
        )
        require(actual == choice, "selection index mismatch")
        counts[actual] += batch


def verify(row):
    job = row.job
    truth = [
        [(r + p * b, p) for p, r, b in table(job.family, job.seeds[0], x)]
        for x in TARGETS
    ]
    optimum = [solve(t)[0] for t in truth]
    require(abs(fmean(optimum) - row.best) < 1e-10, "different optimum")
    models = {}
    values = {}
    checked = set()
    for name, arm in row.arms.items():
        tag = (arm.design, name if name in ("D", "X") else "")
        if tag not in checked:
            allocation(job, row.budget, arm, name)
            checked.add(tag)
        if arm.counts not in models:
            models[arm.counts] = Model(job.family, *job.seeds[:2], arm.counts)
        require(
            models[arm.counts].policy(arm.smooth) == arm.actions, "different actions"
        )
        scores = [
            solve(cells, arm.actions[6 * i : 6 * i + 6])[0]
            for i, cells in enumerate(truth)
        ]
        gaps = [a - b for a, b in zip(optimum, scores, strict=True)]
        require(
            abs(fmean(scores) - arm.value) < 1e-10
            and abs(max(gaps) - arm.gap) < 1e-10
            and abs(gaps[arm.worst] - arm.gap) < 1e-10,
            "different return or gap",
        )
        values[name] = scores
    if row.local:
        for pair in PAIRS:
            a, b = (values[k] for k in pair)
            d = [x - y for x, y in zip(a, b, strict=True)]
            e = row.local[pair]
            require(
                max(
                    abs(max(d) - e.high),
                    abs(min(d) + e.decline),
                    abs(d[e.high_index] - e.high),
                    abs(d[e.low_index] + e.decline),
                )
                < 1e-10,
                "different extreme",
            )
