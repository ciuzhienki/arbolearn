"""Rank histories without evaluation data and construct the two planning controls."""

import math
from bisect import bisect_right
from dataclasses import dataclass
from statistics import fmean

import worlds as w
from worlds import BUDGETS, CUTS, MASKS, RULES, TABLES, e, m, require


def solve(cells, pi=None):
    """Backward induction on one or more complete empirical contexts."""
    n = len(cells) // 3
    require(n % 6 == 0 and n * 3 == len(cells), "wrong context count")
    v = [0.0] * (n + 2)
    q = [0.0] * (n * 3)
    for i in reversed(range(n)):
        j = i // 2 * 2 + 2
        g = 0.95 if i % 6 < 4 else 0.0
        if pi is None:
            for k in range(3 * i, 3 * i + 3):
                r, p = cells[k]
                q[k] = r + g * ((1 - p) * v[j] + p * v[j + 1])
            v[i] = max(q[3 * i : 3 * i + 3])
        else:
            r, p = cells[3 * i + pi[i]]
            v[i] = r + g * ((1 - p) * v[j] + p * v[j + 1])
    return math.fsum(v) / n, q


def observed(rows):
    return [(r / n, h / n) for r, h, n in rows]


def rank(rows, policies, fixed):
    require(len(policies) == 7, "ranking candidates")
    values = [solve(rows, pi)[0] for pi in policies]
    require(all(map(math.isfinite, values)), "nonfinite score")
    return e.screen.choose(values, fixed)


def coefficients(xs, q):
    mean = fmean(xs)
    square = [x * x for x in xs]
    u = [x - mean for x in xs]

    def dot(a, b):
        return math.fsum(x * y for x, y in zip(a, b, strict=True))

    slope = dot(u, square) / dot(u, u)
    wv = [v - fmean(square) - slope * y for v, y in zip(square, u, strict=True)]
    for k in range(18):
        col = q[k::18]
        a = dot(wv, col) / dot(wv, wv)
        b = dot(u, col) / dot(u, u) - a * slope
        yield fmean(col) - mean * b - fmean(square) * a, b, a


def interpolate(xs, q, points):
    scores = []
    for x in points:
        i = min(len(xs) - 2, bisect_right(xs, x) - 1)
        require(0 <= i and xs[i] <= x <= xs[i + 1], "outside interpolation range")
        y = (x - xs[i]) / (xs[i + 1] - xs[i])
        scores.extend(
            (1 - y) * q[j] + y * q[j + 18] for j in range(18 * i, 18 * i + 18)
        )
    return e.panel.policy(scores)


@dataclass(frozen=True)
class Policy:
    anchor: bytes
    gap: bytes


def planners(xs, raw, center=None):
    """Fill the original anchors before admitting any center labels."""
    completed, _, pool = m.complete(xs, raw)
    grid = xs
    if center is not None:
        at = xs.index(0.75)
        grid = xs[:at] + (0.5,) + xs[at:]
        completed[at * 18 : at * 18] = observed(center)
        pool = [
            (
                (math.fsum(r for r, _, _ in group) + center[k][0])
                / (sum(n for _, _, n in group) + center[k][2]),
                (sum(h for _, h, _ in group) + center[k][1])
                / (sum(n for _, _, n in group) + center[k][2]),
            )
            for k in range(18)
            for group in (raw[k::18],)
        ]
    q = solve(completed)[1]
    merged = solve(pool)[1]
    shrunk = solve(
        [
            (0.75 * r + 0.25 * pool[k % 18][0], 0.75 * p + 0.25 * pool[k % 18][1])
            for k, (r, p) in enumerate(completed)
        ]
    )[1]
    coeff = list(coefficients(grid, q))

    def actions(points):
        return (
            interpolate(grid, q, points),
            e.panel.policy([c + x * (b + x * a) for x in points for c, b, a in coeff]),
            e.panel.policy(merged) * len(points),
            interpolate(grid, shrunk, points),
        )

    return tuple(
        Policy(a, b) for a, b in zip(actions(xs), actions(e.MIDPOINTS), strict=True)
    )


def policy(fit, index):
    return Policy(fit.anchor[index], fit.gap[index])


def choices(job, probes, fits, controls, v, t):
    """Indices use only the observed anchors and probes on the corresponding path."""
    k = controls[v, t, "K"]
    k0 = controls[v, t - 84, "K"]
    full = fits[True, v, t]
    donor = fits[False, v, t]
    short = fits[True, v, t - 84]
    selected = rank(m.complete(job.xs, full.table)[0], full.anchor[:7], k)
    other = rank(m.complete(job.xs, donor.table)[0], donor.anchor[:7], k)
    start = 6 * job.xs.index(job.extra)
    loc = 6 if job.alternate == 0.375 else 12
    a = rank(
        observed(probes[0]), [pi[start : start + 6] for pi in short.anchor[:7]], k0
    )
    interior = [
        rank(observed(p), [pi[:6] for pi in short.probes[:7]], k0) for p in probes[1:3]
    ]
    alt = [
        rank(observed(p), [pi[loc : loc + 6] for pi in short.probes[:7]], k0)
        for p in probes[3:]
    ]
    return {"S": selected, "X": other, "K": k, "U": 0, "F": 7, "A": a}, interior, alt


def deploy(job, probes, fits, controls, v, t):
    constant, interior, alt = choices(job, probes, fits, controls, v, t)
    full = fits[True, v, t]
    short = fits[True, v, t - 84]
    fixed = {
        key: policy(short if key == "A" else full, i) for key, i in constant.items()
    }
    base = planners(job.xs, full.table)
    fixed.update(zip(TABLES, base, strict=True))
    fixed["P"] = base[controls[v, t, "P"]]
    for j in range(2):
        indices = dict(constant, I=interior[j], O=interior[1 - j], J=alt[j])
        methods = dict(fixed)
        for key in ("I", "J", "O"):
            methods[key] = policy(short, indices[key])
        enhanced = planners(job.xs, short.table, probes[j + 1])
        methods.update(
            ("center_" + name, p) for name, p in zip(TABLES, enhanced, strict=True)
        )
        methods["H"] = enhanced[controls[v, t, "H"]]
        yield indices, methods


def tune(records, score):
    """Only old-task exact returns enter the development screen."""
    totals = {}
    for job, probes, fits in records:
        require(job.family in w.OLD, "new law used for tuning")
        truth = job.law(e.MIDPOINTS)
        for v in MASKS:
            for t in CUTS:
                current = fits[True, v, t]
                sets = {"K": current.gap[:7]}
                if t in BUDGETS:
                    for group, step, center in (
                        ("P", t, None),
                        ("H", t - 84, probes[1]),
                    ):
                        plans = planners(job.xs, fits[True, v, step].table, center)
                        sets[group] = [p.gap for p in plans]
                for group, actions in sets.items():
                    totals.setdefault((v, t, group), []).append(
                        [score(truth, pi)[0] for pi in actions]
                    )
    rows = [("visible", "step", "control", "method", "return")]
    choice = [("visible", "step", "control", "rule")]
    fixed = {}
    for key, values in totals.items():
        require(len(values) == 2 * w.PANELS["development"], "incomplete development")
        names = RULES if key[-1] == "K" else TABLES
        means = [fmean(column) for column in zip(*values, strict=True)]
        index = e.panel.choose(means)
        fixed[key] = index
        rows.extend((*key, n, v) for n, v in zip(names, means, strict=True))
        choice.append((*key, names[index]))
    require(len(fixed) == 16, "missing development choices")
    return fixed, w.text(rows), w.text(choice)
