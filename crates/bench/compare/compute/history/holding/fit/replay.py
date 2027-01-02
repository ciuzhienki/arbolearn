"""Replay complete scalar trajectories independently of the optimized worker."""

import math
from collections import Counter

from bank import bank_model, choose, direct, ends, require, solve


def power(x, k):
    result = 1.0
    while k:
        if k % 2:
            result *= x
        x *= x
        k //= 2
    return result


def forward(w, x):
    acts = []
    scores = []
    for state in x:
        h = w[512:544]
        for i, z in enumerate(state):
            base = 32 * i
            for j in range(32):
                h[j] += z * w[base + j]
        for k in range(32):
            h[k] = max(0.0, h[k])
        acts.append(h)
        for a in range(4):
            q = w[672 + a]
            offset = 544 + 32 * a
            for k, v in enumerate(h):
                q += v * w[offset + k]
            scores.append(q)
    return acts, scores


def gradient(w, x, h, error):
    g = [0.0] * 676
    for i, obs in enumerate(x):
        back = [0.0] * 32
        for a, d in enumerate(error[i * 4 : i * 4 + 4]):
            g[672 + a] += d
            start = 544 + 32 * a
            for j, v in enumerate(h[i]):
                g[start + j] += d * v
                if v > 0.0:
                    back[j] += d * w[start + j]
        for k, z in enumerate([*obs, 1.0]):
            offset = 32 * k
            for j, u in enumerate(back):
                g[offset + j] += z * u
    return g


def static_labels(case, n, rows):
    # Evaluate the independently verified policy with the worker's arithmetic order.
    policy = direct(case, n)
    exact = solve(bank_model(case, n), policy)
    system = []
    for s, a in enumerate(policy):
        counts = rows[s * 4 + a]
        r = [int(j == s) - 0.99 * counts[j] / n for j in range(11)]
        system.append(r + [counts[12] / n])
    for col, pivot in enumerate(system):
        for r in system[col + 1 :]:
            multiplier = r[col] / pivot[col]
            for j in range(col, 12):
                r[j] -= multiplier * pivot[j]
    v = [0.0] * 11
    for i in reversed(range(11)):
        r = system[i]
        rhs = r[11]
        for j in range(i + 1, 11):
            rhs -= r[j] * v[j]
        v[i] = rhs / r[i]
        require(abs(v[i] - float(exact[i])) < 1e-10, "static value")
    return targets("D", rows, n, v)


def targets(method, rows, n, future):
    if method == "D2":
        raw = targets("D", rows, n, future)
        future = [max(x[0][0] for x in raw[j : j + 4]) for j in range(0, 44, 4)]
    if method == "I":
        goals = [0.99 * x for x in future] + [0.0, 1.0]
        return [[(goals[j], c) for j, c in sorted(r.items())] for r in rows]
    out = []
    diag = []
    for i, r in enumerate(rows):
        v = r[12] / n
        diag.append(0.99 * r[i // 4] / n)
        for j, c in sorted(r.items()):
            if j < 11 and j != i // 4:
                v += (0.99 * c / n) * future[j]
        out.append(v)
    if method in {"R", "G"}:
        ratios = [
            b / ((100 * n - 99 * rows[j][j // 4]) / (100 * n))
            for j, b in enumerate(out)
        ]
        if method == "R":
            return [[(r, 1)] for r in ratios]
        future = [max(ratios[j : j + 4]) for j in range(0, 44, 4)]
    return [[(x + diag[j] * future[j // 4], 1)] for j, x in enumerate(out)]


def replay(case, n, method, checks):
    w = case.initial.copy()
    m, v = [0.0] * 676, [0.0] * 676
    stop = ends(method)
    marks = {t: [0.0] * 676 for t in stop}
    rows = [Counter(b[:n]) for b in case.bank]
    fixed = static_labels(case, n, rows) if method == "S" else None
    copies = {"H14": 14, "H100": 100}.get(method, 1)
    low, high, clipped = math.inf, -math.inf, 0
    worst = 0.0
    for step in range(1, max(stop) + 1):
        h, q = forward(w, case.features)
        if (step - 1) % copies == 0:
            frozen = q
        y = [frozen[4 * i + a] for i, a in enumerate(choose(case.order, q))]
        slopes = []
        for pred, obs in zip(q, fixed or targets(method, rows, n, y), strict=True):
            d = 0.0
            count = 0
            for k, times in obs:
                diff = pred - k
                d += times * max(-1.0, min(1.0, diff))
                clipped += times * int(abs(diff) > 1.0)
                count += times
                low, high = min(low, k), max(high, k)
            slopes.append(d / count)
        g = gradient(w, case.features, h, slopes)
        b1, b2 = 1 - power(0.9, step), 1 - power(0.999, step)
        for i, d in enumerate(g):
            z = d / 44
            m[i] = 0.9 * m[i] + 0.1 * z
            v[i] = 0.999 * v[i] + 0.001 * z * z
            w[i] -= 0.004 * (m[i] / b1) / (math.sqrt(v[i] / b2) + 1e-5)
        for t, sums in marks.items():
            if t // 3 <= step <= t and step % (t // 12) == 0:
                for i, y in enumerate(w):
                    sums[i] += y
        if step in marks:
            for kind, weights in (("L", w), ("U", [x / 9 for x in marks[step]])):
                item = checks[method, 1, step, kind]
                q = forward(weights, case.features)[1]
                worst = max(
                    worst,
                    abs(item.low - low),
                    abs(item.high - high),
                    max(abs(a - b) for a, b in zip(item.scores, q, strict=True)),
                )
                require(
                    clipped == item.clips and choose(case.order, q) == item.policy,
                    "witness choices",
                )
    require(worst <= 1e-7, "witness mismatch")
    return n, method, max(stop), 2 * len(stop), worst
