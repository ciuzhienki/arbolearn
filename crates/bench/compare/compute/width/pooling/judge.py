"""Freeze one search configuration and calculate paired outcomes with deployment bills."""

import math
from collections import Counter
from functools import cache

from ledger import LIMIT, PARTS, POOL, SEARCH, STATES, WIDTH

# isort: split
from inference import paired, probability
from measure import render
from plan import require

ALPHA = 0.05 / 32
DELTA = 1e-9


def rank(data, name):
    regret = []
    rows = 0
    for t in STATES:
        trials = data[t]
        span = math.fsum(x.span for x in trials)
        regret.append(
            math.fsum(q for x in trials for q in x.losses[name]) / span if span else 0.0
        )
        rows += sum(
            x.deploy[name]["recurrent"] + x.deploy[name]["initial"] for x in trials
        )
    return math.fsum(regret) / 3, rows, name


def selection(dev, val):
    require(set(dev) == set(val) == set(STATES), "holdout")
    shortlist = sorted(SEARCH, key=lambda name: rank(dev, name))[:2]
    chosen = min(shortlist, key=lambda name: rank(val, name))
    return {"First": shortlist[0], "Second": shortlist[1], "Search": chosen}


@cache
def risk(events, n):
    require(0 <= events <= n and n > 0, "severe pool count")
    if events == n:
        return 1.0
    coefficients = [math.comb(n, j) for j in range(events + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        x = (lo + hi) / 2
        if (
            math.fsum(a * x**j * (1 - x) ** (n - j) for j, a in enumerate(coefficients))
            > ALPHA
        ):
            lo = x
        else:
            hi = x
    return hi


@cache
def critical(n):
    lo, hi = 0.0, 16.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if probability(mid, n - 1) > 2 * ALPHA:
            lo = mid
        else:
            hi = mid
    return hi


def total(c, n=8):
    return (
        sum(c[k] for k in ("sample_ns", "fit_ns", "solve_ns", "cache_ns", "graph_ns"))
        + c["infer_ns"] * n / POOL
    )


def aggregate(group):
    counter = Counter()
    for c in group:
        counter.update(c)
    return counter


def pair(trials, name, control):
    t = trials[0].task
    n = len(trials)
    require(
        n == 256
        and all(
            x.panel == ("blind-a" if i < 128 else "blind-b")
            for i, x in enumerate(trials)
        ),
        "panel order",
    )
    delta = [
        a - b
        for x in trials
        for a, b in zip(x.losses[name], x.losses[control], strict=True)
    ]
    pools = [delta[i : i + POOL] for i in range(0, n * POOL, POOL)]
    changes = [math.fsum(v) / POOL for v in pools]
    a = math.fsum(changes[:128]) / 128
    b = math.fsum(changes[128:]) / 128
    estimate = paired(changes)
    err = math.sqrt(
        math.fsum((x - estimate.mean) ** 2 for x in changes) / (n * (n - 1))
    )
    upper = estimate.mean + critical(n) * err if min(changes) != max(changes) else None
    wins = sum(d < -DELTA for d in delta)
    losses = sum(d > DELTA for d in delta)
    severe = sum(d > LIMIT[t] for d in delta)
    events = sum(max(x) > LIMIT[t] for x in pools)
    bound = risk(events, n)
    margin = LIMIT[t] * 0.01
    threshold = max(a, b) < margin and events / n < 0.05
    passed = threshold and upper is not None and upper < margin and bound < 0.05
    improved = passed and upper < 0 and max(a, b) < 0
    ratios = []
    for group in (trials[:128], trials[128:]):
        clocks = [total(aggregate(x.deploy[m] for x in group)) for m in (name, control)]
        ratios.append(clocks[0] / clocks[1])
    status = (
        "better"
        if improved
        else "pass"
        if passed
        else "point"
        if threshold
        else "outside"
    )
    worst = max(range(len(delta)), key=delta.__getitem__)
    i, k = divmod(worst, POOL)
    trial = trials[i]
    return (
        t,
        name,
        control,
        estimate.mean,
        estimate.lo,
        estimate.hi,
        a,
        b,
        upper if upper is not None else "-",
        wins,
        losses,
        severe,
        events,
        bound,
        status,
        *ratios,
        trial.panel,
        trial.index,
        k,
        trial.actions[name][k],
        trial.actions[control][k],
        delta[worst],
    )


def summaries(dev, val, final, selected):
    costs = []
    for label, data in (("dev", dev), ("validation", val), ("blind", final)):
        for t, p in data.items():
            c = aggregate(x.work for x in p)
            columns = "draws sample_ns models fit_ns edges ridge sweeps backups solve_ns cache_ns read_ns scan_ns graph_ns nodes graph_edges initial recurrent visits infer_ns"
            costs.append([label, t, len(p), *(c[k] for k in columns.split())])
    paired_rows = []
    reports = []
    bills = []
    chosen = selected["Search"]
    own = SEARCH[chosen][0]
    for t in WIDTH:
        trials = final[t]
        for first, second in dict.fromkeys(
            [("Pool", "Mean"), (chosen, own), (chosen, "Pool"), (chosen, "Mean")]
        ):
            paired_rows.append(pair(trials, first, second))
        for name in (
            *PARTS,
            *SEARCH,
            *(k + "Prior" for k in ("Pool", "Short", "Mean")),
        ):
            reference = (
                SEARCH[name][0]
                if name in SEARCH
                else name.removesuffix("Prior")
                if name.endswith("Prior")
                else "Mean"
            )
            losses = [v for x in trials for v in x.losses[name]]
            n = len(losses)
            changed = sum(
                a != b
                for x in trials
                for a, b in zip(x.actions[name], x.actions[reference], strict=True)
            )
            reports.append(
                [
                    t,
                    name,
                    n,
                    math.fsum(losses) / n,
                    sum(v <= DELTA for v in losses),
                    max(losses),
                    reference,
                    changed,
                ]
            )
            if name.endswith("Prior"):
                continue
            c = aggregate(x.deploy[name] for x in trials)
            fields = "draws used models sample_ns fit_ns edges sweeps backups solve_ns cache_ns graph_ns nodes graph_edges initial recurrent visits infer_ns"
            on_demand = total(c) - c["cache_ns"] - c["infer_ns"] + c["scan_ns"]
            bills.append(
                [
                    t,
                    name,
                    *(c[k] for k in fields.split()),
                    c["tried"] / n,
                    c["depth"] / n,
                    total(c, 1) / len(trials) / 1000,
                    total(c) / n / 1000,
                    on_demand / n / 1000 if name in PARTS else "-",
                ]
            )
    return {
        "matrix.tsv": render(
            "task method roots regret optimal worst reference changed", reports
        ),
        "paired.tsv": render(
            "task method control delta lo hi a b upper wins losses severe events risk status time_a time_b panel pool slot action other worst",
            paired_rows,
        ),
        "deploy.tsv": render(
            "task method " + fields + " tried depth one_us eight_us scan_us", bills
        ),
        "work.tsv": render("stage task pools " + columns, costs),
        "choice.tsv": render(
            "stage regret rows method",
            [
                (s, *rank(d, k))
                for s, d in (("dev", dev), ("validation", val))
                for k in SEARCH
            ],
        ),
    }
