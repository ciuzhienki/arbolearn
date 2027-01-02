"""Scalar replay independent of the Rust gradient, optimizer and prediction code."""

import math

from design import RATES, draw, require


def gap(x, y, relative=False):
    require(math.isfinite(x) and math.isfinite(y), "nonfinite witness")
    if not relative:
        return abs(x - y)
    require(y or x == 0.0, "zero mismatch")
    return abs(x - y) / abs(y) if y else 0.0


def total(xs):
    # Preserve the specified left-to-right reduction across Python versions.
    t = 0.0
    for x in xs:
        t += x
    return t


def ipow(x, n):
    t = 1.0
    while n:
        if n % 2:
            t *= x
        x *= x
        n //= 2
    return t


def features(i):
    x = [0, 4, 8, 12, 16, 2, 6, 10, 14][i // 6]
    return (x / 8 - 1, (i // 2) % 3 - 1, 2 * (i % 2) - 1, 1.0)


FEATURES = tuple(map(features, range(54)))


def initialize(seed):
    return [
        (2 * draw(seed, j) - 1) * math.sqrt(6 / 35) if j < 96 or 128 <= j < 224 else 0.0
        for j in range(227)
    ]


def predict(m, i):
    a, b, c, _ = FEATURES[i]
    hidden = [
        max(0.0, m[96 + j] + a * m[j] + b * m[32 + j] + c * m[64 + j])
        for j in range(32)
    ]
    y = m[224:]
    for j, z in enumerate(hidden):
        y[0] += m[128 + j] * z
        y[1] += m[160 + j] * z
        y[2] += m[192 + j] * z
    return hidden, y


def grad(m, i, h, e, out):
    for a in range(3):
        out[224 + a] += e[a]
    for j, z in enumerate(h):
        if z > 0:
            x = m[j + 128] * e[0] + m[j + 160] * e[1] + m[j + 192] * e[2]
            for k, value in enumerate(FEATURES[i]):
                out[j + 32 * k] += value * x
            out[j + 128] += z * e[0]
            out[j + 160] += z * e[1]
            out[j + 192] += z * e[2]


def derivative(m, i, h, g):
    a, b, c, _ = FEATURES[i]
    result = g[224:]
    for j, z in enumerate(h):
        if z > 0:
            slope = g[j] * a + g[32 + j] * b + g[64 + j] * c + g[96 + j]
            for k in range(3):
                p = 128 + j + k * 32
                result[k] += slope * m[p] + z * g[p]
    return result


def targets(frames, values, old):
    future = [
        0.95 * cached[q.index(max(q))] for q, cached in zip(values, old, strict=True)
    ]
    return [
        [
            r + (future[(k // 6 + 1) * 2 + y] if k % 18 < 12 else 0.0)
            for k, (r, y) in enumerate(half)
        ]
        for half in frames
    ]


def gradient(m, hidden, values, labels, code):
    first, second = [0.0] * 227, [0.0] * 227
    for i in range(30):
        rows = [[v - y[i * 3 + a] for a, v in enumerate(values[i])] for y in labels]
        if code == 0:
            grad(m, i, hidden[i], rows[0], first)
            grad(m, i, hidden[i], rows[1], second)
        else:
            if 10 <= code < 18:
                rows = [[max(-1.0, min(1.0, r)) for r in half] for half in rows]
            grad(m, i, hidden[i], [(x + y) * 0.5 for x, y in zip(*rows)], first)
    a = [x / 90 for x in first]
    if code == 0:
        b = [x / 90 for x in second]
        return [(x + y) * 0.5 for x, y in zip(a, b)], total(x * y for x, y in zip(a, b))
    return a, total(x * x for x in a)


def loss(values, labels):
    return (
        math.fsum(
            (values[i // 3][i % 3] - y) ** 2
            for half in labels
            for i, y in enumerate(half)
        )
        / 360
    )


def update_adam(m, g, first, second, t, rate):
    b, c = 1 - ipow(0.9, t), 1 - ipow(0.999, t)
    for i, v in enumerate(g):
        first[i] = 0.9 * first[i] + 0.1 * v
        second[i] = 0.999 * second[i] + 0.001 * v * v
        m[i] -= rate * (first[i] / b) / (math.sqrt(second[i] / c) + 1e-8)


def check(row, seed, frames, fraction):
    for code in row.clocks:
        m = initialize(seed)
        frozen = None
        stale = 2 <= code < 18 and (code - 2) % 8 >= 4
        first, second, sums = [0.0] * 227, [0.0] * 227, [0.0] * 227
        rise = 0
        largest = delta = signal_error = 0.0
        cur = [predict(m, i) for i in range(30)]
        for t, pair in enumerate(frames, 1):
            h, q = zip(*cur)
            if stale and (t - 1) % 14 == 0:
                frozen = q
            labels = targets(pair, q, frozen or q)
            g, d = gradient(m, h, q, labels, code)
            if 2 <= code < 18:
                update_adam(m, g, first, second, t, RATES[(code - 2) % 4])
            else:
                norm = total(z * z for z in g)
                c = (
                    total(y * y for i in range(30) for y in derivative(m, i, h[i], g))
                    / 90
                )
                eta = (fraction if code == 18 else 1.0) * (
                    max(0.0, d) / c if c else 0.0
                )
                actual = row.report[code][t - 1]
                for x, y in zip([d, norm, c, eta], actual[:4], strict=True):
                    signal_error = max(signal_error, gap(x, y, True))
                require(actual[4] == (c == 0 and any(g)), "curvature flag")
                m = [x - eta * v for x, v in zip(m, g)]
            require(all(map(math.isfinite, m)), "witness weights")
            cur = [predict(m, i) for i in range(30)]
            if code in (0, 1, 18):
                change = loss([z for _, z in cur], labels) - loss(q, labels)
                require(math.isfinite(change), "witness loss")
                rise += change > 1e-12
                largest = max(largest, change)
            sums = [a + b for a, b in zip(sums, m)]
            for read in "LM":
                if (code, t, read) not in row.values:
                    continue
                pred = m if read == "L" else [x / t for x in sums]
                expected = (v for i in range(54) for v in predict(pred, i)[1])
                delta = max(
                    delta,
                    max(
                        gap(x, y)
                        for x, y in zip(
                            row.values[code, t, read], expected, strict=True
                        )
                    ),
                )
        require(
            delta < 1e-7 and signal_error < 1e-7,
            f"witness {code} {delta} {signal_error}",
        )
        yield (
            code,
            delta,
            signal_error,
            len(frames),
            rise if code in (0, 1, 18) else "",
            largest if code in (0, 1, 18) else "",
        )
