"""Replay the scalar network independently with separate forward and adjoint steps."""

import math

from world import CELLS, draw, require, sequence


def power(x, n):
    v = 1.0
    while n:
        if n % 2:
            v *= x
        n //= 2
        x *= x
    return v


def forward(w, features):
    h = [
        max(0.0, w[48 + k] + x * w[k] + y * w[16 + k] + z * w[k + 32])
        for x, y, z in features
        for k in range(16)
    ]
    q = []
    for i in range(56):
        value = w[80]
        for j in range(16):
            value += h[16 * i + j] * w[64 + j]
        q.append(value)
    return h, q


def moves(rows):
    result = {}
    for k, key in enumerate(CELLS):
        if key not in rows:
            continue
        t, z, _ = key
        choices = []
        for y in rows[key]:
            dest = 8 * (t + 1) + 2 * (z - 1) + int(y >= 0.5)
            reject = dest if t < 6 else 56
            buy = dest - 2 if t < 6 and z > 1 else 56
            choices.append((reject, buy, y / 4))
        result[k] = choices
    return result


def replay(seed, rows, code, end, record):
    include, period, rate = sequence(code)
    feat = [(t / 3 - 1, (2 * z - 5) / 3, (2 * j - 1) * include) for t, z, j in CELLS]
    w = [
        (2 * draw(seed, k) - 1) * math.sqrt(6 / (19 if k < 48 else 17))
        if k < 48 or 64 <= k < 80
        else 0.0
        for k in range(81)
    ]
    m, v, total = ([0.0] * 81 for _ in range(3))
    labels = moves(rows)
    maximum = 0.0
    count = 0
    for t in range(1, end + 1):
        hidden, q = forward(w, feat)
        q.append(0.0)
        if (t - 1) % period == 0:
            old = q
        g = [0.0] * 81
        for k, samples in labels.items():
            y = 0.0
            for r, b, f in samples:
                y += old[r] if q[r] >= q[b] + f else old[b] + f
            error = q[k] - y / len(samples)
            g[80] += error
            for j, h in enumerate(hidden[k * 16 : k * 16 + 16]):
                if h:
                    g[64 + j] += error * h
                    delta = w[64 + j] * error
                    for b, x in enumerate(feat[k]):
                        g[16 * b + j] += delta * x
                    g[48 + j] += delta
        r1, r2 = 1 - power(0.9, t), 1 - power(0.999, t)
        for i, value in enumerate(g):
            a = value / len(labels)
            m[i] = 0.9 * m[i] + 0.1 * a
            v[i] = 0.999 * v[i] + 0.001 * a * a
            w[i] -= rate * (m[i] / r1) / (math.sqrt(v[i] / r2) + 1e-8)
            total[i] += w[i]
        if t in (128, 256):
            for name in "LM":
                key = f"N{code}.{t}.{name}"
                if key in record:
                    net = w if name == "L" else [z / t for z in total]
                    expect = forward(net, feat)[1]
                    require(all(map(math.isfinite, expect)), "invalid scalar readout")
                    maximum = max(
                        maximum,
                        max(
                            abs(p - q) for p, q in zip(expect, record[key], strict=True)
                        ),
                    )
                    count += 1
    require(maximum <= 1e-7 and count, "replay error")
    return end, count, maximum
