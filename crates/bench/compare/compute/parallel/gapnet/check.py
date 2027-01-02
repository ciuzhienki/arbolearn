"""Verify sampled labels, shared continuations, and all first-action decisions."""

import math
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.extend(str(HERE.parent / folder) for folder in ("forecast", "fronts"))
from replay import Map, costs, draw
from scores import blocks, errors
from witness import UNIT, Witness, inputs, rounded

__all__ = ["HERE", "METHODS", "blocks", "errors", "read"]

METHODS = ("Z", "AL", "AN", "M", "G", "Full", "Lazy", "R")
W = range(32)
MASK = 2**64 - 1


def station(h, j):
    return ((h // 8 + j // 8) % 4) * 8 + (h + j) % 8


def pair(seed, t, h):
    state = 0xB477000000000000 + (seed << 16) + 256 * t + h

    def sample(m):
        nonlocal state
        while True:
            state = (state + 0x9E3779B97F4A7C15) & MASK
            x = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
            x ^= x >> 31
            if x >= 2**64 % m:
                return x % m

    a, b = sample(32), sample(31)
    return a, b + (b >= a)


def labels(lines):
    # The continuation vector at any state depends on its current station alone.
    fixed = costs()
    for seed in range(0x4E4E0000, 0x4E4E0080):
        v = [0] * 1024
        samples = []
        for t in range(7, -1, -1):
            fares = [draw(seed, 32, t * 32 + j) for j in W]
            base = [[fares[a] + v[32 * h + a] for a in W] for h in W]
            v = [
                max(map(int.__add__, row, base[r % 32])) for r, row in enumerate(fixed)
            ]
            block = []
            for h in W:
                i, j = pair(seed, t, h)
                a, b = (32 * h + station(h, k) for k in (i, j))
                x, y = (v[r] - max(map(int.__add__, fixed[r], fares)) for r in (a, b))
                block.append([i, j, x, y])
            samples.append(block)
        for block in reversed(samples):
            for expected in block:
                assert list(map(int, next(lines).split())) == expected


def product(n):
    # Binary32 factors in subnormal units, exact product in squared units.
    shift = max(149, abs(n).bit_length() - 24)
    high, rest = divmod(abs(n), 1 << shift)
    half = 1 << (shift - 1)
    if rest > half or (rest == half and high % 2):
        high += 1
    return (high if n >= 0 else -high) << (shift - 149)


class Vector:
    def __init__(self, file):
        params = struct.unpack("<11648f", file.read_bytes())
        self.w = [int(x * UNIT) for x in params]

    def forecast(self, game, h, local):
        old = inputs(game, 1024 + 33 * h)
        order = [station(h, j) for j in W]
        x = [16 * local[a] for a in order] + old[32:64] + old[72:]
        assert len(x) == 88
        p = self.w
        z = p[8448:8544]
        for i, v in enumerate(x):
            for k in range(96):
                z[k] = rounded(128 * z[k] + p[i * 96 + k] * v)
        result = [0.0] * 32
        for j, a in enumerate(order):
            value = p[11616 + j]
            for k, d in enumerate(z):
                if d > 0:
                    value = product(value * UNIT + d * p[8544 + j * 96 + k])
            result[a] = local[a] + 32 * (value / UNIT)
        return result


def solvers(game):
    # Reconstruct the bound order, but update the exact values by exhaustive max.
    fixed = costs()
    no_revisit = [[fixed[32 * (a ^ 4) + h][a] for a in W] for h in W]
    v = [0] * 1024
    relaxed = [0] * 32
    counter = [0] * 32
    for t in range(7, 0, -1):
        f = game.fares[t]
        base = [[f[a] + v[h * 32 + a] for a in W] for h in W]
        if t > 1:
            relaxed = [max(f[a] + row[a] + relaxed[a] for a in W) for row in no_revisit]
        else:
            upper = [max(f[a] + row[a] + relaxed[a] for a in W) for row in fixed]
        v = [max(map(int.__add__, row, base[r % 32])) for r, row in enumerate(fixed)]
        for h in W:
            bounds = sorted(
                ((base[h][a] + no_revisit[h][a], a) for a in W), key=lambda u: -u[0]
            )
            for p in W:
                r = 32 * p + h
                best = -1000
                for bound, a in bounds:
                    if bound <= best:
                        break
                    counter[p if t == 1 else 0] += 1
                    best = max(best, base[h][a] + fixed[r][a])
                assert best == v[r]
        if t == 2:
            later = sum(counter)
            counter = [0] * 32
    return upper, later, counter


def audit(row, clocks, lines, models, scalar):
    assert list(map(int, next(lines).split())) == row
    seed = row[0]
    starts = row[1:33]
    order = row[33:]
    assert len(set(starts)) == 32 and sorted(order) == list(range(16))
    assert len(clocks) == 17 and clocks[0] == seed and min(clocks[1:]) > 0
    game = Map(32, seed)
    r, later, counts = solvers(game)
    need = {s % 32 for s in starts}
    vector = {}
    for h in need:
        local = [game.row(1024 + 32 * h + a)[1] for a in W]
        vector[h] = {
            "AL": local,
            "Z": [0] * 32,
            "R": r[32 * h : 32 * h + 32],
            **{m: net.forecast(game, h, local) for m, net in models.items()},
        }
    if scalar:
        h = starts[0] % 32
        vector[h]["AN"] = [
            32 * struct.unpack("<f", scalar.forward(inputs(game, 1024 + 32 * h + a)))[0]
            for a in W
        ]

    runs = {}
    work = []
    for index, ns in zip(order, clocks[1:], strict=True):
        method = METHODS[index % 8]
        roots = starts[:1] if index < 8 else starts
        groups = {s % 32 for s in roots}
        tag, inspected = map(int, next(lines).split())
        expected = later + sum(counts[h] for h in groups) if method == "Lazy" else 0
        assert tag == index and inspected == expected
        work.append((len(roots), method, len(groups), inspected, ns))
        scores = []
        for s in roots:
            a, *numbers = next(lines).split()
            q = list(map(float, numbers))
            assert (
                len(q) == 32
                and all(map(math.isfinite, q))
                and int(a) == q.index(max(q))
            )
            if method in ("Full", "Lazy"):
                assert q == game.q[s]
            else:
                gain = game.row(s)[5]
                cache = vector[s % 32]
                if method not in cache:
                    assert method == "AN"
                    cache[method] = [q[i] - gain[i] for i in W]
                assert q == [gain[i] + cache[method][i] for i in W]
                if method == "R":
                    assert all(q[i] >= game.q[s][i] for i in W)
            scores.append((seed, s, game.q[s], q, int(a)))
        runs[index] = scores
    for j in range(8):
        assert runs[j] == runs[j + 8][:1]
    return {name: runs[j + 8] for j, name in enumerate(METHODS)}, work


def read(lines, folder, weights, requests, clocks):
    models = {m: Vector(folder / (m + ".f32")) for m in ("M", "G")}
    scalar = Witness(weights) if weights else None
    labels(lines)
    fits = []
    for name in ("M", "G"):
        for step in range(1, 17):
            m, x = next(lines).split()
            assert m == name and math.isfinite(float(x)) and float(x) >= 0
            fits.append((name, step, float(x)))
    rows = {m: [] for m in METHODS}
    work = []
    for job, clock in zip(requests, clocks, strict=True):
        results, counts = audit(job, clock, lines, models, scalar)
        for name, choices in results.items():
            rows[name].extend(choices)
        work.extend(counts)
    assert next(lines, None) is None
    return rows, work, fits
