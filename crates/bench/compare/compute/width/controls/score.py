"""Lock settings on two development panels and assess paired regret on untouched pools."""

import math
from functools import cache

from inference import paired, probability
from measure import render
from panels import CEILING, CELLS, EPS, NAMES, POOL, SEVERE, SIMPLE, WIDTH, aliases
from plan import require

ALPHA = 0.05 / 48


def select(dev, val, cells):
    names = {}
    for name in NAMES:
        key = tuple(aliases(t, b)[name] for t, b, _ in cells)
        names.setdefault(key, name)

    def rank(data, name):
        regrets = []
        cost = 0
        for cell in cells:
            m = data.get(cell, name)
            span = math.fsum(data.span[cell[0]])
            regrets.append(math.fsum(m.losses) / span if span else 0.0)
            cost += m.rows
        return math.fsum(regrets) / len(cells), name != "T16", cost, name

    finalists = sorted(names.values(), key=lambda name: rank(dev, name))[:4]
    if "T16" not in finalists:
        finalists.append("T16")
    return min(finalists, key=lambda name: rank(val, name))


def key(cell):
    return "-".join(map(str, cell))


def selection(dev, val):
    groups = {"Global": CELLS}
    groups.update({f"Omit-{t}": [x for x in CELLS if x[0] != t] for t in WIDTH})
    groups.update({key(c): [c] for c in CELLS})
    return {label: select(dev, val, cells) for label, cells in groups.items()}


@cache
def precise(events, n):
    if events == n:
        return 1.0
    terms = [math.comb(n, k) for k in range(events + 1)]
    low, high = 0.0, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        cdf = math.fsum(c * mid**k * (1 - mid) ** (n - k) for k, c in enumerate(terms))
        if cdf > ALPHA:
            low = mid
        else:
            high = mid
    return high


@cache
def critical(n):
    low, high = 0.0, 12.0
    for _ in range(64):
        x = (low + high) / 2
        if probability(x, n - 1) > 2 * ALPHA:
            low = x
        else:
            high = x
    return high


def contrast(data, c, start, reference, formal):
    t, _, _ = c
    a, b = (data.get(c, k) for k in (start, reference))
    changes = [x - y for x, y in zip(a.losses, b.losses, strict=True)]
    pools = [changes[i : i + POOL] for i in range(0, len(changes), POOL)]
    n = len(pools)
    require(n == 256, "blind pool count")
    values = [math.fsum(x) / POOL for x in pools]
    diff = paired(values)
    d1 = math.fsum(values[:128]) / 128
    d2 = math.fsum(values[128:]) / 128
    threshold = SEVERE[t]
    severe = sum(x > threshold for x in changes)
    events = sum(max(x) > threshold for x in pools)
    wins = sum(x < -EPS for x in changes)
    losses = sum(x > EPS for x in changes)
    worst = max(range(len(changes)), key=changes.__getitem__)
    upper = risk = stress = half = point = passed = improved = "-"
    if formal:
        se = math.sqrt(math.fsum((x - diff.mean) ** 2 for x in values) / (n * (n - 1)))
        half = critical(n) * se
        upper = diff.mean + half if se or a is b else "-"
        risk = precise(events, n) if a is not b else 0.0
        stress = diff.mean + CEILING[t] * math.sqrt(2 * math.log(1 / ALPHA) / n)
        margin = threshold / 100
        point = int(
            max(d1, d2) < margin and events / n < 0.05 and 100 * a.rows <= 102 * b.rows
        )
        passed = int(point and upper != "-" and upper < margin and risk < 0.05)
        improved = int(passed and upper < 0 and max(d1, d2) < 0)
    return (
        start,
        reference,
        len(changes),
        d1,
        d2,
        diff.mean,
        diff.lo,
        diff.hi,
        wins,
        losses,
        severe,
        events,
        changes[worst],
        worst // POOL,
        worst % POOL,
        a.rows,
        b.rows,
        half,
        upper,
        risk,
        stress,
        point,
        passed,
        improved,
    )


def compare(data, selected, partner):
    rows = []
    for c in CELLS:
        global_rule = selected["Global"]
        fixed = selected[key(c)]
        tests = [
            ("play", global_rule, "T16"),
            ("local", global_rule, fixed),
            ("omit", selected["Omit-" + c[0]], "T16"),
            ("omit-local", selected["Omit-" + c[0]], fixed),
            ("transfer", partner, "T16"),
            ("transfer-local", partner, fixed),
            ("local-play", fixed, "T16"),
            *((name, global_rule, name) for name in SIMPLE),
        ]
        for label, start, ref in tests:
            rows.append(
                (*c, label, *contrast(data, c, start, ref, label in ("play", "local")))
            )
    return render(
        "task visits prior pair rule against roots a b mean lo hi wins losses severe pools worst pool slot rows control_rows half upper risk hoeffding point passed improved",
        rows,
    )


def matrix(data):
    for c in CELLS:
        t, b, p = c
        for name in sorted(set(aliases(t, b).values())):
            m = data.get(c, name)
            k = len(m.losses)
            d = math.fsum(m.losses)
            opp = math.fsum(data.span[t])
            yield (
                t,
                b,
                p,
                name,
                k,
                opp / k,
                (math.fsum(data.best[t]) - d) / k,
                d / k,
                d / opp if opp else 0.0,
                m.hits,
                m.admitted,
                m.tried,
                m.visits,
                k,
                m.rows - k,
                m.visits + k - m.rows,
                m.depth / k,
                m.ns / k / 1000,
            )
    for t in WIDTH:
        for name in SIMPLE:
            m = data.get((t, 0, 0), name)
            k = len(m.losses)
            d = math.fsum(m.losses)
            opp = math.fsum(data.span[t])
            i = k if name == "sweep" else 0
            yield (
                t,
                0,
                "-",
                name,
                k,
                opp / k,
                (math.fsum(data.best[t]) - d) / k,
                d / k,
                d / opp if opp else 0.0,
                m.hits,
                "-",
                "-",
                0,
                i,
                m.rows - i,
                0,
                0,
                m.ns / k / 1000 if m.ns else "-",
            )


def outcomes(dev, val, data, selected, partner):
    costs = []
    for phase, group in [("dev", dev), ("validation", val), ("blind", data)]:
        for t in WIDTH:
            c = group.cost[t]
            searches = [
                m for ((task, b, _), _), m in group.stats.items() if t == task and b
            ]
            visits = sum(m.visits for m in searches)
            billed = sum(m.rows for m in searches)
            prior = group.get((t, 0, 0), "mean")
            sweep = group.get((t, 0, 0), "sweep")
            require(
                c["roots"] == sum(len(m.losses) for m in searches),
                "physical root volume",
            )
            costs.append(
                (
                    phase,
                    t,
                    c["pools"],
                    c["draws"],
                    c["forecasts"],
                    c["fit_ns"],
                    c["roots"],
                    visits,
                    billed,
                    visits + c["roots"] - billed,
                    c["search_ns"],
                    prior.ns,
                    sweep.rows,
                    sweep.ns,
                )
            )
    return {
        "matrix.tsv": render(
            "task budget prior name roots opportunity payoff regret normalized hits admitted tried visits initial recurrent cached depth us",
            matrix(data),
        ),
        "paired.tsv": compare(data, selected, partner),
        "costs.tsv": render(
            "phase task pools draws forecasts fit_ns roots visits rows cached search_ns mean_ns sweep_rows sweep_ns",
            costs,
        ),
    }
