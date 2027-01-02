"""Independently reconstruct observations and all six deployed policies."""

import gzip
import hashlib
import json
import math
from decimal import Decimal as D
from decimal import localcontext
from functools import cache

from world import EPS, METHODS, POSITIONS, REGIMES, process, require

# isort: split
import review as ref


def integer_law(task, j, i, a):
    if task != "buffer":
        return ref.model(task, j, i, a)
    t, s = divmod(i % 6, 2)
    top = (48 + 96 * s, 64 + 544 * s + 12 * j, 440 + 120 * s + 25 * j)[a]
    g = math.gcd(top, 800)
    payoff = ((-24, 12 + 18 * t)[s], 2 * s, (-9, -19)[s])[a]
    return top // g, 800 // g, payoff, payoff


def replay(root, task, i):
    prefix = f"first-policy/1/{root}/{task}/{i}"
    extra = 7 if ref.draw(prefix, "layout")(2) else 1
    anchors = [0, 1, 2, 6, 8] if extra == 1 else [0, 2, 6, 7, 8]
    draw = ref.draw(prefix, "mask")
    masks = []
    for _ in range(6):
        coord = ref.shuffle(draw, 5)
        actions = ref.shuffle(draw, 3) * 2
        masks.append(
            [actions[coord.index(k) % 3 : coord.index(k) % 3 + 2] for k in range(5)]
        )
    one = [[[0, 0, 0] for _ in range(3)] for _ in range(30)]
    two = [[[0, 0, 0] for _ in range(3)] for _ in range(30)]
    for k, j in enumerate(anchors):
        for h in range(6):
            state = 6 * k + h
            for pos, a in enumerate(masks[h][k]):
                top, den, r0, r1 = integer_law(task, j, state, a)
                take = ref.draw(prefix, f"draw/{state}/{a}")
                results = bytes(
                    take(den) < top for _ in range(256 if pos == 0 else 128)
                )
                for target, n in ((two, 128), (one, 256)):
                    if n > len(results):
                        continue
                    n1 = results[:n].count(1)
                    target[state][a] = [n, n1 * r1 + (n - n1) * r0, n1 if h < 4 else 0]
    return anchors, (one, two)


def check_observations(task, regime):
    env = process(task, regime)
    for i, rows in enumerate(env.cells):
        for a, (r, p) in enumerate(rows):
            t, s = divmod(i % 6, 2)
            x = D(2 * (i // 6) + 1) / 16
            if task == "buffer":
                _, _, lo, hi = integer_law(task, 0, i, a)
                # Use direct formulas in sixteenths for the held-out grid.
                prob = (6 + 12 * s, 8 + 68 * s + 12 * x, 55 + 15 * s + 25 * x)[a] / D(
                    100
                )
            elif task == "recovery":
                prob = 1 - (1 - D(50 + 35 * s) / (100 + 200 * x * x)) * D("0.6") ** a
                lo, hi = -18 * a, 100 - 18 * a
            else:
                prob = D(60 + 30 * s) / 100 / (1 + x) ** a
                hi = (0, 16, 26)[a] + 20 * s
                lo = hi - 25 * (1 + t)
            if regime == "shift":
                prob = prob * D("0.8") + D("0.1")
            require(
                abs(prob - D(p)) < D("1e-15")
                and abs((lo + (hi - lo) * prob) / 100 - D(r)) < D("1e-15"),
                "assessment law",
            )


def coefficients(z, counts, fit):
    # The native 18 by 18 system is block diagonal. Solve the three action
    # blocks directly, reconstructing fitted targets from empirical outcomes.
    groups = []
    model = [[], []]
    for a in range(3):
        for live in range(2):
            ids = [
                i
                for i, row in enumerate(counts)
                if row[a][0] > 0 and (not live or i % 6 < 4)
            ]
            gram = [
                [
                    D(j == k) + sum(z[i][j] * z[i][k] * counts[i][a][0] for i in ids)
                    for k in range(6)
                ]
                for j in range(6)
            ]
            inv, _ = ref.inverse(gram)
            require(inv is not None, "linear model solve")
            rhs = [
                sum(z[i][k] * counts[i][a][1 + live] for i in ids)
                / (1 if live else 100)
                for k in range(6)
            ]
            model[live].append(ref.multiply(inv, rhs))
            if live == 0:
                groups.append((ids, inv, gram))
    require(ref.close(fit["linear"], model), "linear transition or reward model")
    norm = max(ref.infinity(g) for _, _, g in groups)
    cond = norm * max(ref.infinity(m) for _, m, _ in groups)
    require(cond <= D("1e10") and fit["status"] == "ok", "condition")
    best = [D(0)] * 30
    require(
        len(fit["moves"]) == len(fit["weights"]) == len(fit["checks"]) == 8, "rounds"
    )
    for native, moves, (reported, error) in zip(
        fit["weights"], fit["moves"], fit["checks"], strict=True
    ):
        require(
            abs(D(reported) - cond) <= cond * D("1e-7") and 0 <= error <= 1e-11,
            "numerical check",
        )
        fitted = []
        residual = D(0)
        rhs_norm = D(0)
        for a, (ids, inv, gram) in enumerate(groups):
            rhs = [D(0)] * 6
            for i in ids:
                n, pay, good = counts[i][a]
                y = D(pay) / 100
                if i % 6 < 4:
                    j = 2 * (i // 2 + 1)
                    y += ref.DISCOUNT * ((n - good) * best[j] + good * best[j + 1])
                for k, u in enumerate(z[i]):
                    rhs[k] += u * y
            fitted.append(ref.multiply(inv, rhs))
            w = [D(u) for u in native[6 * a : 6 * a + 6]]
            rhs_norm = max(rhs_norm, *map(abs, rhs))
            residual = max(
                residual,
                *(abs(u - v) for u, v in zip(ref.multiply(gram, w), rhs, strict=True)),
            )
        scale = norm * max(abs(D(v)) for v in native) + rhs_norm
        require(residual <= D("1e-11") * scale, "reconstructed residual")
        require(ref.close(native, [u for w in fitted for u in w]), "FQI coefficients")
        scores = list(zip(*(ref.multiply(z, w) for w in fitted), strict=True))
        require(ref.decision(scores) == moves, "FQI improvement trace")
        best = list(map(max, scores))
    return model, fitted


@cache
def interpolation(anchors, target):
    x = D(target) / 2
    left = max(i for i, v in enumerate(anchors) if v < x)
    right = left + 1
    f = (x - anchors[left]) / (anchors[right] - anchors[left])
    basis = [[D(1), D(v), D(v * v)] for v in anchors]
    inv, _ = ref.inverse(
        [[sum(r[i] * r[j] for r in basis) for i in range(3)] for j in range(3)]
    )
    beta = ref.multiply(inv, [D(1), x, x * x])
    return left, right, f, ref.multiply(basis, beta)


def response(anchors, counts, x, h, a):
    donors = {
        D(j): counts[6 * k + h][a]
        for k, j in enumerate(anchors)
        if counts[6 * k + h][a][0]
    }
    i = max((v for v in donors if v <= x), default=min(donors))
    j = min((v for v in donors if v >= x), default=max(donors))
    f = D(0) if i == j else (x - i) / (j - i)
    r, p = (
        (1 - f) * donors[i][l] / donors[i][0] + f * donors[j][l] / donors[j][0]
        for l in (1, 2)
    )
    return r / 100, p


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def predictions(anchors, counts, fit):
    z = [ref.feature(anchors[i // 6], i) for i in range(30)]
    model, fqi = coefficients(z, counts, fit)
    plans = ref.plans(anchors, counts)
    local = plans["Local"]
    for x in POSITIONS:
        j = x.numerator
        left, right, f, basis = interpolation(tuple(anchors), j)
        scores = [[[D(0)] * 3 for h in range(6)] for m in METHODS]
        for h in reversed(range(6)):
            v = ref.feature(D(j) / 2, h)
            for a in range(3):
                scores[0][h][a] = dot(v, fqi[a])
                scores[1][h][a] = (1 - f) * local[6 * left + h][a] + f * local[
                    6 * right + h
                ][a]
                scores[3][h][a] = sum(
                    k * local[6 * i + h][a] for i, k in enumerate(basis)
                )
                scores[4][h][a] = plans["Pooled"][h][a]
                p = max(0, min(1, dot(v, model[1][a])))
                for index, (r, prob) in (
                    (2, response(anchors, counts, D(j) / 2, h, a)),
                    (5, (dot(v, model[0][a]), p)),
                ):
                    future = D(0)
                    if h < 4:
                        y = 2 * (h // 2 + 1)
                        lo = max(scores[index][y])
                        hi = max(scores[index][y + 1])
                        future = ref.DISCOUNT * (lo + prob * (hi - lo))
                    scores[index][h][a] = r + future
        yield scores


def inspect(anchors, counts, fit):
    policy = [[] for _ in METHODS]
    error = 0.0
    for expected, actual in zip(
        predictions(anchors, counts, fit), fit["values"], strict=True
    ):
        for m, (xs, ys) in enumerate(zip(expected, actual, strict=True)):
            for x, y in zip(xs, ys, strict=True):
                require(all(math.isfinite(v) for v in y), "nonfinite score")
                error = max(
                    error, max(abs(float(v) - u) for v, u in zip(x, y, strict=True))
                )
                act = next(i for i, v in enumerate(y) if max(y) - v <= EPS)
                require(ref.decision([x]) == [act], "deployed action")
                policy[m].append(act)
    require(error < 1e-8, "deployed predictions")
    return policy, error


def group(job):
    path, root, task, size = job
    ident = hashlib.sha256()
    data = []
    high = 0.0
    with localcontext() as ctx, gzip.open(path, "rb") as raw:
        ctx.prec = 44
        for regime in REGIMES:
            check_observations(task, regime)
        for i in range(size):
            anchors, logs = replay(root, task, i)
            pair = []
            for visible, counts in enumerate(logs, 1):
                line = next(raw)
                ident.update(line)
                metadata, body = line.split(b"\t")
                require(
                    json.loads(metadata) == [i, visible, anchors, counts],
                    "replay mismatch",
                )
                policies, error = inspect(anchors, counts, json.loads(body))
                high = max(high, error)
                pair.append(
                    [
                        [process(task, regime).evaluate(p) for p in policies]
                        for regime in REGIMES
                    ]
                )
            data.append(pair)
        require(not raw.read(1), "trailing fit")
    return ident.hexdigest(), data, high
