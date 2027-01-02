"""Recover each logged row and all policy decisions without the CPU executable."""

import sys
from bisect import bisect
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STREAM = Path(__file__).resolve().parent.parent
sys.path[1:1] = [str(STREAM), str(STREAM / "choice")]

import audit
import empirical
import tape
from cohort import COUNTS, MODELS, TOL, UNIT
from compute.system.replay import MASK, words
from records import BUDGETS, FIXED, dates, require
from verify import predictions


def index(generator, n):
    require(n > 0, "empty menu")
    while True:
        x = n * next(generator)
        if (x & MASK) >= 2**64 % n:
            return x >> 64


def replay(task, seed, menus):
    tape.shuffled_indices(task, seed, menus)
    options = tape.edges(task)
    stream, draws, preferences = (words(seed + i * UNIT) for i in range(1, 4))
    boundaries = (1 / 3, 2 / 3) if task == "lake" else (0.1, 0.35, 0.7, 0.9)
    states = []
    base = 0
    for menu in menus:
        if menu:
            states.append((base, len(menu), index(preferences, len(menu))))
            base += len(menu)
    require(base == len(options), "invalid model dimensions")
    history = [Counter() for _ in options]
    for t in range(1, max(BUDGETS) + 1):
        for base, n, preferred in states:
            a = index(stream, n) if next(stream) >> 57 == 0 else preferred
            ticket = ((next(draws) >> 11) + 0.5) / 2**53
            j = bisect(boundaries, ticket)
            if (j and ticket - boundaries[j - 1] < 1e-12) or (
                j < len(boundaries) and boundaries[j] - ticket < 1e-12
            ):
                raise ValueError("ambiguous transition at a sampling boundary")
            history[base + a][options[base + a][j]] += 1
        if t in BUDGETS:
            yield [x.copy() for x in history]


def model(window, menus, expected):
    cells = window["cells"]
    require(len(cells) == len(expected), "cell count")
    tables = []
    counts = []
    pairs = iter(zip(cells, expected, strict=True))
    for menu in menus:
        row = []
        support = []
        for _ in menu:
            events, true = next(pairs)
            require(
                len(events) == len(true) and tape.observed(events) == true,
                "different sampled events",
            )
            n = true.total()
            support.append(n)
            row.append(empirical.reconstruct(events, menus, n) if n else None)
        require(not menu or sum(support) == window["end"], "incomplete sweep")
        counts.append(tuple(support))
        tables.append(tuple(row))
    return tuple(tables), tuple(counts)


def plan(menus, kernel, counts, minimum):
    order = tuple(
        tuple(a for a in m if row[a] >= minimum)
        for m, row in zip(menus, counts, strict=True)
    )
    require(
        all(bool(m) == bool(s) for m, s in zip(menus, order, strict=True)),
        "no supported action",
    )
    compact = tuple(
        tuple(state[a] for a in slots)
        for state, slots in zip(kernel, order, strict=True)
    )
    return [
        next(a for a, v in zip(menu, values, strict=True) if max(values) - v <= TOL)
        if menu
        else 0
        for menu, values in zip(order, empirical.plan(compact), strict=True)
    ]


def actions(q, menus, counts, minimum):
    result = []
    for values, menu, row in zip(q, menus, counts, strict=True):
        eligible = [i for i, a in enumerate(menu) if row[a] >= minimum]
        require(eligible, "empty decision")
        result.append(menu[max(eligible, key=values.__getitem__)])
    return bytes(result)


def allowed(counts, candidate, reference):
    return all(
        x == y or min(row[x], row[y]) >= 2
        for x, y, row in zip(candidate, reference, counts, strict=True)
    )


def choose(values, anchor, eligible):
    baseline = values[anchor]
    winner = max(v for v, ok in zip(values, eligible, strict=True) if ok)
    return next(
        (
            i
            for i, v in enumerate(values)
            if eligible[i] and v - baseline > TOL and winner - v <= TOL
        ),
        anchor,
    )


@dataclass
class Fit:
    task: str
    end: int
    menus: list
    counts: list
    forecasts: dict
    plans: dict
    pooled: str
    repeated: str
    eligible: set
    scores: dict

    def policy(self, name, minimum):
        if name == "plan":
            return self.plans[minimum]
        return actions(self.forecasts[name], self.menus, self.counts, minimum)


def inspect_window(task, legal, window, reads, expected, anchor):
    end = window["end"]
    require(
        set(window)
        == {
            "end",
            "cells",
            "predictions",
            "scores",
            "pooled",
            "repeated",
            "allowed",
            "plans",
        },
        "window fields",
    )
    kernel, counts = model(window, legal, expected)
    live = [s for s, row in enumerate(legal) if row]
    menus = [legal[s] for s in live]
    active = [counts[s] for s in live]
    records = predictions(window, None)
    bits = [r["q"] for r in records] + [reads[t] for t in dates(end)]
    forecasts = {
        name: audit.decode(bits, menus) for name, bits in zip(MODELS, bits, strict=True)
    }
    policies = [actions(forecasts[name], menus, active, 1) for name in FIXED]
    estimates = [empirical.estimate(kernel, policy) for policy in policies]
    audit.vector(window["scores"], len(FIXED))
    require(
        all(
            abs(x - y) < 1e-9 for x, y in zip(estimates, window["scores"], strict=True)
        ),
        "empirical policy score",
    )
    admissible = [allowed(active, policy, policies[anchor]) for policy in policies]
    require(
        admissible == window["allowed"]
        and all(type(x) is bool for x in window["allowed"]),
        "different repeat gate",
    )
    pooled = choose(estimates, anchor, [True] * len(FIXED))
    repeated = choose(estimates, anchor, admissible)
    require(
        (pooled, repeated) == (window["pooled"], window["repeated"]),
        "different elected average",
    )
    plans = {}
    for floor, reported in zip(COUNTS, window["plans"], strict=True):
        calc = plan(legal, kernel, counts, floor)
        require(calc == reported, "different planning policy")
        plans[floor] = bytes(calc[s] for s in live)
    return Fit(
        task,
        end,
        menus,
        active,
        forecasts,
        plans,
        FIXED[pooled],
        FIXED[repeated],
        {name for name, ok in zip(FIXED, admissible, strict=True) if ok},
        dict(zip(FIXED, estimates, strict=True)),
    )


def inspect(task, trajectory, anchors):
    info = trajectory["info"]
    menus = info["legal"]
    _, _, truth = audit.oracle(task)
    for m, row in zip(menus, truth, strict=True):
        require(
            all(type(a) is int for a in m) and sorted(m) == list(range(len(row))),
            "physical slot order",
        )
    parameters = (len(truth) + 1) * 127 + max(map(len, truth)) * 128
    require(info["parameters"] == parameters, "model dimension")
    tape_draws = replay(task, info["spec"]["seed"], menus)
    checks = {}
    for window, anchor, sampled in zip(
        trajectory["windows"], anchors, tape_draws, strict=True
    ):
        points = window["predictions"]["points"]
        for t, projection in zip(dates(window["end"]), points, strict=True):
            require(
                checks.setdefault(t, projection) == projection,
                "inconsistent shared projection",
            )
        yield inspect_window(
            task, menus, window, dict(trajectory["reads"]), sampled, anchor
        )
