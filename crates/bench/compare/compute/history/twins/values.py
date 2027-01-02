"""Evaluate fixed policies in both worlds. No return flows back into selection."""

import math
from dataclasses import dataclass
from statistics import fmean

from policies import deploy, solve
from worlds import BUDGETS, MASKS, SIGNS, e, m, require


def score(laws, policy, mask=None, add=-1):
    """Forward occupancy, backward induction, and first visits to unsupported actions."""
    n = len(policy)
    require(n * 3 == len(laws) and n % 6 == 0, "policy shape")
    values = [0.0] * (n + 2)
    for i in reversed(range(n)):
        p, r, b = laws[3 * i + policy[i]]
        if i % 6 < 4:
            j = i // 2 * 2 + 2
            r += 0.95 * ((1 - p) * values[j] + p * values[j + 1])
        values[i] = r + p * b
    mass = [1.0] * n
    safe = [1.0] * n
    augmented = [1.0] * n
    value = risk = combined = 0.0
    for i, a in enumerate(policy):
        p, r, b = laws[3 * i + a]
        value += mass[i] * (r + b * p)
        if mask and a not in mask[i]:
            risk += safe[i]
            safe[i] = 0.0
            if i // 6 != add:
                combined += augmented[i]
                augmented[i] = 0.0
        if i % 6 < 4:
            j = i // 2 * 2 + 2
            mass[j] += 0.95 * mass[i] * (1 - p)
            mass[j + 1] += 0.95 * mass[i] * p
            if mask:
                safe[j] += safe[i] * (1 - p)
                safe[j + 1] += safe[i] * p
                augmented[j] += augmented[i] * (1 - p)
                augmented[j + 1] += augmented[i] * p
    require(
        abs(math.fsum(values) - value) < 1e-10
        and 0 <= combined <= risk + 1e-10
        and risk <= n + 1e-10,
        "forward value or support probability",
    )
    return value / n, min(1.0, risk / n), min(1.0, combined / n)


def legal(laws):
    table = [(r + b * p, p) for p, r, b in laws]
    best, q = solve(table)
    require(abs(best - score(laws, e.panel.policy(q))[0]) < 1e-12, "legal bound")
    return best


@dataclass
class Case:
    index: int
    values: tuple
    picks: tuple
    bounds: dict


def evaluate_law(job, probes, fits, fixed):
    selected = {
        (v, t): tuple(deploy(job, probes, fits, fixed, v, t))
        for v in MASKS
        for t in BUDGETS
    }
    state = job.law(job.xs)
    orders = m.orders(job.seeds[2])
    laws = [job.law(e.MIDPOINTS, s) for s in SIGNS]
    ceiling = [legal(x) for x in laws]
    cache = [{}, {}]
    anchors = {}
    for (v, t), actions in selected.items():
        mask = tuple(row[:v] for row in orders) if v == 1 else None
        metrics = []
        choices = []
        bounds = {}

        def gap(j, policy):
            if policy not in cache[j]:
                result = score(laws[j], policy)[0]
                require(result <= ceiling[j] + 1e-10, "policy exceeded optimum")
                cache[j][policy] = result
            return cache[j][policy]

        for j, (picks, policies) in enumerate(actions):
            choices.append(picks)
            table = {}
            for name, pi in policies.items():
                key = (v, pi.anchor)
                if key not in anchors:
                    anchors[key] = score(
                        state, pi.anchor, mask, job.xs.index(job.extra)
                    )
                known, original, extra = anchors[key]
                table[name] = (
                    gap(j, pi.gap),
                    known,
                    original,
                    extra if name == "A" else original,
                )
            metrics.append(table)
        for end in (t, t - 84):
            candidates = fits[True, v, end].gap[:7]
            vs = [[gap(j, pi) for pi in candidates] for j in range(2)]
            perfect = fmean(max(q) for q in vs)
            common = max((x + y) / 2 for x, y in zip(*vs, strict=True))
            require(common <= perfect + 1e-12, "information upper bound")
            bounds[end] = (
                fmean(ceiling),
                perfect,
                common,
                perfect - common,
                int(perfect - common > 1e-10),
            )
            for name in ("I", "A", "J", "O") if end < t else ("S", "K", "U", "X"):
                avg = fmean(b[name][0] for b in metrics)
                limit = perfect if name in ("I", "J", "O") else common
                require(avg <= limit + 1e-10, "candidate upper bound")
        yield (
            (job.family, v, t),
            Case(job.index, tuple(metrics), tuple(choices), bounds),
        )


def describe(rows):
    """Equally weight independent laws. Keep signs separate for support summaries."""
    for name in rows[0].values[0]:
        for j, sign in enumerate(SIGNS):
            yield (
                name,
                sign,
                *(fmean(r.values[j][name][k] for r in rows) for k in range(4)),
            )
