"""Paired whole-policy comparisons and independent graph risk limits."""

import math
import statistics
from collections import defaultdict
from functools import cache

from study import (
    BOUND,
    BUDGETS,
    NAMES,
    ORIGIN,
    SEVERE,
    STATES,
    TASKS,
    WIDTH,
    configs,
    require,
)

ALPHA = 0.05 / 30
Z = statistics.NormalDist().inv_cdf(1 - ALPHA)
mean = statistics.fmean


def render(header, rows):
    def fmt(x):
        if type(x) is bool:
            return str(int(x))
        if isinstance(x, float):
            require(math.isfinite(x), "nonfinite summary")
            return "0" if abs(x) < 1e-11 else f"{x:.9g}"
        return str(x)

    lines = [header.split(), *rows]
    require(all(len(row) == len(lines[0]) for row in lines), "wrong summary width")
    return "".join("\t".join(map(fmt, row)) + "\n" for row in lines)


def bounded(values, r):
    require(min(values) >= -r, "invalid lower endpoint")
    if min(values) == -r:
        return -r
    total = math.fsum(math.log1p(x / r) for x in values)
    return max(-r, r * math.expm1((total + math.log(ALPHA)) / len(values)) - 1e-10)


@cache
def upper(k, n):
    require(0 <= k <= n, "invalid binomial sample")
    if k == n:
        return 1.0
    if not k:
        return -math.expm1(math.log(ALPHA) / n)
    constant = math.log(math.comb(n, k))
    lo, hi = k / n, 1.0
    for _ in range(54):
        p = (lo + hi) / 2
        mass = total = math.exp(constant + k * math.log(p) + (n - k) * math.log1p(-p))
        for j in range(k, 0, -1):
            mass *= j * (1 - p) / ((n + 1 - j) * p)
            total += mass
            if mass < 1e-16 * total:
                break
        if total > ALPHA:
            lo = p
        else:
            hi = p
    return hi


def selection(groups):
    chosen = {}
    rows = []
    for task in TASKS[:3]:
        for b in BUDGETS:
            for name in ("uniform", "joint"):

                def stats(panel, c, task=task, b=b, name=name):
                    items = groups[panel][task, b, name, c]
                    return (
                        -mean(x.value for x in items),
                        sum(x.recurrent for x in items),
                        c,
                    )

                choices = configs(task)
                first = sorted(choices, key=lambda c: stats("dev", c))[:2]
                winner = min(first, key=lambda c: stats("validation", c))
                chosen[task, b, name] = winner
                for c in choices:
                    x, u, _ = stats("dev", c)
                    y, v, _ = stats("validation", c)
                    rows.append(
                        [task, b, name, c, -x, -y, u, v, c in first, c == winner]
                    )
    return chosen, render(
        "task b schedule config dev validation dev_rows validation_rows advanced selected",
        rows,
    )


def audit_cost(panel, task, clocks, runs):
    n = len(clocks)
    parts = [sum(col) / 1e6 for col in zip(*clocks, strict=True)]
    return [
        panel,
        task,
        n,
        n * STATES[task] * WIDTH[task] * 48,
        len(runs),
        sum(r.visits for r in runs),
        sum(r.initial for r in runs),
        sum(r.recurrent for r in runs),
        *parts,
        sum(r.schedule_ns for r in runs) / 1e6,
        sum(r.search_ns for r in runs) / 1e6,
    ]


def split(values):
    n = len(values) // 2
    require(n * 2 == len(values), "uneven panel lengths")
    return mean(values[:n]), mean(values[n:])


def rate(k, n):
    return k / n if n else "-"


def metrics(task, b, name, runs, zero):
    n = len(runs)
    total = n * STATES[task]
    initial = sum(x.initial for x in runs)
    visits = sum(x.visits for x in runs)
    ids = {(x.panel, x.index) for x in runs}
    require(len(ids) == n and len({x.plan for x in runs}) == 1, "mismatched panels")
    differences = [x.value - y.value for x, y in zip(runs, zero, strict=True)]
    reverse = sum(
        x.frozen * y < 0 and min(abs(x.frozen), abs(y)) > 1e-9
        for x, y in zip(runs, differences, strict=True)
    )
    values = [x.value for x in runs]
    return [
        task,
        b,
        name,
        runs[0].plan,
        n,
        *split(values),
        mean(values),
        mean(x.optimum - x.value for x in runs),
        total,
        initial,
        sum(x.admitted for x in runs),
        sum(x.tried for x in runs),
        sum(x.hits for x in runs),
        visits,
        sum(x.recurrent for x in runs),
        total - initial,
        mean(x.depth for x in runs),
        rate(sum(x.zero_score for x in runs), visits),
        *[
            mean(getattr(x, k) for x in runs)
            for k in ("estimated_mass", "old_mass", "new_mass", "frozen")
        ],
        mean(differences),
        reverse,
        *[
            mean(getattr(x, k) for x in runs) / 1000
            for k in ("preparation_ns", "schedule_ns", "search_ns", "actual_ns")
        ],
    ]


def changed(a, b):
    mask = sum(
        1 << j
        for j, (x, y) in enumerate(zip(a.choices, b.choices, strict=True))
        if x != y
    )
    return mask != 0, bool(mask & (a.reachable | b.reachable))


def risk(k, n):
    ka, kb = k
    a, b = n
    limit = upper(ka + kb, a + b)
    insufficient = not a or not b or a + b < 125
    ok = not insufficient and limit < 0.05 and max(ka / a, kb / b) < 0.05
    return [
        a + b,
        rate(ka + kb, a + b),
        limit if a + b else "-",
        a,
        b,
        insufficient,
        ok,
    ]


def counts(flags):
    h = len(flags) // 2
    return sum(flags[:h]), sum(flags[h:])


def comparison(task, b, arm, peer, group):
    pairs = list(zip(group[arm], group[peer], strict=True))
    require(
        all((x.panel, x.index) == (y.panel, y.index) for x, y in pairs),
        "unpaired graphs",
    )
    diffs = [x.value - y.value for x, y in pairs]
    a, c = split(diffs)
    lo = bounded(diffs, BOUND[task])
    avg = mean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    lower = avg - Z * se
    app = se > 0 and min(a, c, lower) > 0
    exact = app and lo > 0
    bad = [d < -SEVERE[task] for d in diffs]
    changed_maps, reached = zip(*(changed(x, y) for x, y in pairs), strict=True)
    require(
        all(r or abs(d) < 1e-9 for r, d in zip(reached, diffs, strict=True)),
        "unreachable change in value",
    )
    losses = counts(bad)
    limits = [
        risk(losses, counts(m)) for m in ([True] * len(pairs), changed_maps, reached)
    ]
    safe = all(row[-1] for row in limits)
    best = sum(d > SEVERE[task] for d in diffs)
    most = max(diffs, key=abs)
    rest = (math.fsum(diffs) - most) / (len(diffs) - 1)
    worst = min(range(len(pairs)), key=diffs.__getitem__)
    x, y = pairs[worst]
    key = [task, b, arm, peer]
    rows = [x.initial + x.recurrent - y.initial - y.recurrent for x, y in pairs]
    us = [(x.actual_ns - y.actual_ns) / 1000 for x, y in pairs]
    panel_times = split(us)
    practical = min(a, c) >= -0.01 * SEVERE[task] and max(panel_times) <= 0
    line = [
        *key,
        len(pairs),
        a,
        c,
        avg,
        lower if se else "-",
        lo,
        app,
        exact,
        most,
        rest,
        min(diffs),
        x.panel,
        x.index,
        x.value,
        y.value,
        mean(rows),
        rows.count(0),
        mean(us),
        *panel_times,
    ]
    events = [*key, *losses, best, *[v for block in limits for v in block], safe]
    return line, events, (app, exact, safe, practical)


HEADERS = {
    "collection": "panel task graphs observations maps visits initials recurrent acquisition_ms forecasts_ms compilation_ms pooled_ms scheduling_ms execution_ms",
    "metrics": "task b method config graphs a b_mean value regret states searched admitted tried hits visits recurrent skipped depth zero_product forecast_share old_share new_share frozen_delta true_delta reversals preparation_us schedule_us execution_us total_us",
    "paired": "task b method peer graphs a_delta b_delta mean_delta normal_lower strict_lower normal_pass strict_pass largest_abs_signed leave_out worst panel index chosen_return peer_return mean_rows equal_rows mean_us a_us b_us",
    "risk": "task b method peer severe_a severe_b gains "
    + " ".join(
        f"{kind}_{k}"
        for kind in ("all", "changed", "reachable")
        for k in ("n", "rate", "upper", "a", "b", "insufficient", "pass")
    )
    + " risk_pass",
    "summary": "task b uniform concentrated normal_benefit strict_benefit normal_placement strict_placement risk pooled_veto_clear recommend",
}


def reports(groups, collection, selected):
    tables = defaultdict(list)
    tables["collection"] = collection
    blind = [groups[p] for p in ("blind-a", "blind-b")]
    for task in TASKS:
        source = ORIGIN.get(task, task)
        for b in BUDGETS:
            group = {}
            for panel in blind:
                for (t, budget, name, _), runs in panel.items():
                    if t == task and budget in (0, b):
                        group.setdefault(name, []).extend(runs)
            for name in ("zero", "pooled", *NAMES):
                tables["metrics"].append(
                    metrics(task, b, name, group[name], group["zero"])
                )
            tests = {}
            extras = [
                ("tuned", "uniform"),
                ("tuned", "joint"),
                ("balanced", "floor"),
                ("direct", "zero"),
                ("pooled", "zero"),
                ("play", "uniform"),
                ("uniform", "zero"),
            ]
            for arm, peer in [
                ("joint", name) for name in group if name != "joint"
            ] + extras:
                line, events, tests[arm, peer] = comparison(task, b, arm, peer, group)
                tables["paired"].append(line)
                tables["risk"].append(events)
            benefit = [
                all(tests["joint", p][i] for p in ("uniform", "floor", "zero"))
                for i in (0, 1)
            ]
            placement = [
                all(tests["joint", p][i] for p in ("visits", "gap", "random"))
                for i in (0, 1)
            ]
            risk_ok = all(tests["joint", p][2] for p in ("uniform", "zero"))
            practical = tests["joint", "pooled"][3]
            tables["summary"].append(
                [
                    task,
                    b,
                    selected[source, b, "uniform"],
                    selected[source, b, "joint"],
                    *benefit,
                    *placement,
                    risk_ok,
                    practical,
                    all(benefit + placement + [risk_ok, practical]),
                ]
            )
    return {k + ".tsv": render(HEADERS[k], v) for k, v in tables.items()}
