"""First-history checks in direct scalar arithmetic independent of the Rust implementation."""

import math

from schedule import FIRST, LIMIT, UM, G, H, K, decode, draw, reference, require

total = reference.total


def model(seed, deep):
    if not deep:
        return reference.initialize(seed)
    w = [0.0] * 387
    for a, b, n in [(0, 48, 19), (64, 320, 32), (336, 384, 19)]:
        for j in range(a, b):
            w[j] = (2 * draw(seed, j) - 1) * math.sqrt(6 / n)
    return w


def forward(m, i, deep):
    if not deep:
        return reference.predict(m, i)
    x, t, c, _ = reference.FEATURES[i]
    h = [
        max(0.0, m[48 + j] + x * m[j] + t * m[16 + j] + c * m[32 + j])
        for j in range(16)
    ]
    second = m[320:336]
    for k in range(16):
        start = 64 + k * 16
        for j in range(16):
            second[j] += h[k] * m[start + j]
    z = [max(0.0, s) for s in second]
    scores = m[384:]
    for a in range(3):
        for j in range(16):
            scores[a] += z[j] * m[336 + a * 16 + j]
    return h + z, scores


def back(m, i, h, y, g, deep):
    if not deep:
        reference.grad(m, i, h, y, g)
        return
    d = [0.0] * 16
    e = [0.0] * 16
    for a in range(3):
        g[384 + a] += y[a]
        for j in range(16):
            b = 336 + a * 16 + j
            g[b] += h[16 + j] * y[a]
            if h[16 + j] > 0:
                d[j] += m[b] * y[a]
    for j in range(16):
        g[320 + j] += d[j]
        for k in range(16):
            b = 64 + 16 * k + j
            g[b] += h[k] * d[j]
            if h[k] > 0:
                e[k] += m[b] * d[j]
    for k, x in enumerate(reference.FEATURES[i]):
        for j in range(16):
            g[k * 16 + j] += x * e[j]


def tangent(m, i, h, g, deep):
    if not deep:
        # The independent implementation uses a different input-bias summation order here.
        return reference.derivative(m, i, h, g)
    x, t, c, _ = reference.FEATURES[i]
    dh = [
        g[j + 48] + x * g[j] + t * g[j + 16] + c * g[j + 32] if h[j] > 0 else 0.0
        for j in range(16)
    ]
    dz = g[320:336]
    for j in range(16):
        for k in range(16):
            p = 64 + 16 * k + j
            dz[j] += dh[k] * m[p] + h[k] * g[p]
        if not h[16 + j]:
            dz[j] = 0.0
    out = g[384:]
    for j in range(16):
        for a in range(3):
            pos = 336 + a * 16 + j
            out[a] += dz[j] * m[pos] + h[16 + j] * g[pos]
    return out


def norm(x):
    return total(v * v for v in x)


def step(m, deep, indices, frame, state, code, counter):
    old, first, second = state
    if code >= FIRST:
        loss, period, rate = decode(code)
        if period == 14 and (counter - 1) % 14 == 0:
            old[:] = [forward(m, i, deep)[1] for i in range(30)]
    else:
        loss = "huber" if code == H else "square"
    given = sorted({k // 3 for k in indices})
    outcomes = {frame[k][1] for k in indices} - {31}
    now = {i: forward(m, i, deep) for i in set(given) | outcomes}
    chosen = {i: q.index(max(q)) for i, (_, q) in now.items()}
    g = [0.0] * len(m)
    raw = [0.0] * len(m)
    slopes = {i: [0.0] * 3 for i in given}
    for k in indices:
        i, a = divmod(k, 3)
        reward, j = frame[k]
        if j != 31:
            values = old[j] if old else now[j][1]
            reward += 0.95 * values[chosen[j]]
        e = now[i][1][a] - reward
        slopes[i][a] = max(-1.0, min(1.0, e)) if loss == "huber" else e
    for i in given:
        h = now[i][0]
        if code == K:
            back(m, i, h, slopes[i], raw, deep)
            for a in range(3):
                if slopes[i][a]:
                    jac = [0.0] * len(m)
                    back(m, i, h, [int(k == a) for k in range(3)], jac, deep)
                    slopes[i][a] /= norm(jac)
        back(m, i, h, slopes[i], g, deep)
    v = [d / len(indices) for d in g]
    if code >= FIRST:
        reference.update_adam(m, v, first, second, counter, rate)
        return
    jv = {i: tangent(m, i, now[i][0], v, deep) for i in given}
    curvature = norm(jv[k // 3][k % 3] for k in indices) / len(indices)
    signal = (
        norm(v)
        if code != K
        else max(0.0, total(x * (z / len(indices)) for x, z in zip(v, raw)))
    )
    eta = signal / curvature if curvature else 0.0
    for j, x in enumerate(v):
        m[j] -= x * eta


def witness(seed, frames, design, code, fit, end):
    deep = design == "deep"
    small = design == "small"
    m = model(seed, deep)
    sums = [0.0] * len(m)
    state = ([], [0.0] * len(m), [0.0] * len(m))
    counter = 0
    count = 0
    error = 0.0
    for epoch, (frame, order) in enumerate(frames[:end], 1):
        groups = [order[i : i + 15] for i in range(0, 90, 15)] if small else [range(90)]
        for indices in groups:
            counter += 1
            step(m, deep, indices, frame, state, code, counter)
            require(all(map(math.isfinite, m)), "independent step")
            sums = [x + y for x, y in zip(sums, m)]
        for read in ("L", "M"):
            if (epoch, read) not in fit.pred:
                continue
            params = m if read == "L" else [x / counter for x in sums]
            actual = fit.pred[epoch, read]
            predicted = (z for i in range(54) for z in forward(params, i, deep)[1])
            for p, q in zip(actual, predicted, strict=True):
                error = max(error, reference.gap(p, q))
            count += 1
    require(
        count > 0 and error < 1e-6, f"independent forecast {design} {code}: {error}"
    )
    return counter, count, error


def audit(panel, task, seed, frames, row, picks):
    for design in row.fits:
        codes = (
            set(range(LIMIT)) if not picks else {UM, K, H, G[task][0], picks[design][0]}
        )
        for code in sorted(codes):
            end = (
                768
                if code == UM
                or (design == "main" and (picks or code in (K, H, G[task][0])))
                else 96
            )
            yield (
                panel,
                task,
                design,
                code,
                *witness(seed, frames, design, code, row.fits[design][code], end),
            )
