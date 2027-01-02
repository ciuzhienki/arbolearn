"""Rescore a frozen physical policy on the training law and two changed laws."""

import statistics as st
from functools import cache
from typing import NamedTuple

from calibration import TASKS, TOL, evidence, require, table
from training.quality.refresh.periods.review import START, backup, model

LAWS = {
    "lake": {
        "old": (1 / 3,) * 3,
        "high": (1 / 6, 2 / 3, 1 / 6),
        "low": (5 / 12, 1 / 6, 5 / 12),
    },
    "inventory": {
        "old": (0.1, 0.25, 0.35, 0.2, 0.1),
        "high": (0.05, 0.1, 0.2, 0.35, 0.3),
        "low": (0.30, 0.35, 0.20, 0.10, 0.05),
    },
}
SHIFTS = ("high", "low")


class Outcome(NamedTuple):
    mean: float
    reset: float
    regret: float
    optimal: float
    concordance: float | None
    gap_mae: float | None


@cache
def oracle(task, law):
    edges = model(task)
    weights = LAWS[task][law]
    require(min(weights) > 0 and abs(sum(weights) - 1) < 1e-12, "invalid law")
    for menu in edges:
        for action in menu:
            action[:] = [
                (w, t, r) for w, (_, t, r) in zip(weights, action, strict=True)
            ]
    live = [s for s, menu in enumerate(edges) if menu]
    values = [0.0] * len(edges)
    for _ in range(2000):
        q = [[backup(a, values) for a in menu] for menu in edges]
        updated = [max(row, default=0.0) for row in q]
        if max(abs(x - y) for x, y in zip(updated, values, strict=True)) < 1e-13:
            return edges, live, [q[s] for s in live]
        values = updated
    raise ValueError("value iteration did not converge")


@cache
def returns(task, law, actions):
    edges, live, _ = oracle(task, law)
    chosen = [(s, edges[s][a]) for s, a in zip(live, actions, strict=True)]
    values = [0.0] * len(edges)
    updated = values.copy()
    for _ in range(256):
        for state, branches in chosen:
            total = 0.0
            for p, dest, reward in branches:
                total += p * (reward + 0.95 * values[dest])
            updated[state] = total
        values, updated = updated, values
    return st.fmean(values[s] for s in live), values[START[task]]


def score(fit, readout, law):
    name, minimum = readout.split("/")
    actions = fit.policy(name, int(minimum))
    _, _, truth = oracle(fit.task, law)
    losses = [max(q) - q[a] for q, a in zip(truth, actions, strict=True)]
    concordance = gap = None
    if name != "plan":
        rows = [
            (predicted, [q[a] for a in menu])
            for predicted, q, menu in zip(
                fit.forecasts[name], truth, fit.menus, strict=True
            )
        ]
        metrics = evidence.audit.decisions(rows)
        concordance, gap = metrics["concordance"], metrics["gap_mae"]
    return Outcome(
        *returns(fit.task, law, actions),
        st.fmean(losses),
        st.fmean(x <= TOL for x in losses),
        concordance,
        gap,
    )


def optimal(task, law):
    return [
        {a for a, v in enumerate(row) if max(row) - v <= TOL}
        for row in oracle(task, law)[2]
    ]


def shifts():
    rows = []
    for task in TASKS:
        old = optimal(task, "old")
        previous = bytes(map(min, old))
        for law in LAWS[task]:
            now = optimal(task, law)
            current = bytes(map(min, now))
            both = sum(bool(a & b) for a, b in zip(old, now, strict=True))
            mean, reset = returns(task, law, previous)
            best, start = returns(task, law, current)
            rows.append(
                (
                    task,
                    law,
                    len(now),
                    both,
                    both / len(now),
                    mean,
                    reset,
                    best,
                    start,
                    best - mean,
                    start - reset,
                )
            )
    return table(
        "task law states shared overlap old_mean old_reset optimal_mean optimal_reset lost_mean lost_reset",
        rows,
    )
