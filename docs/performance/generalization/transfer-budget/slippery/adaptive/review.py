"""Audit all choices, then score complete local and shared policies by seed."""

import math
import statistics as st
from collections import defaultdict
from typing import NamedTuple

from evaluate import Scores, average, forward, values
from evidence import HERE, LIVE, hazard, panels, policies, require, risk
from slippery.review import decisions

HISTORY = (3277001, 3387001)
FRESH = (4077001, 4187001)
TOL = 1e-10
METHODS = {
    "full": "full",
    "any": "full",
    "whole": "full",
    "posterior": "full",
    "uniform": "uniform",
    "first": "first",
    "adaptive": "adaptive",
    "pooled": "adaptive",
    "pooled_uniform": "uniform",
    "empirical": "adaptive",
}


class Result(NamedTuple):
    starts: Scores
    reset: Scores
    probes: float
    tail: float
    risky: int
    underestimated: int
    unseen: int
    predicted: float
    actual: float
    square: float
    lower_starts: int
    changed: int


def close(x, y):
    return all(abs(a - b) < 1e-8 for a, b in zip(x, y, strict=True))


def check_history(old, seed, menu, cap, choices):
    for s in LIVE:
        actions, _ = old[seed, menu, cap, s]
        require(
            choices["full"][s] == actions[0] and choices["any"][s] == actions[2],
            "historical mismatch",
        )


def review(first, old):
    path = HERE / f"roots-{first}.csv.xz"
    for seed, menu, cap, roots in panels(path, first, 128):
        choices = policies(roots)
        require(choices.keys() == METHODS.keys(), "method")
        if first in HISTORY:
            check_history(old, seed, menu, cap, choices)
        baseline = values(choices["full"])
        row = {}
        for method, actions in choices.items():
            states = values(actions)
            means = average(states)
            if seed in (first, 3277006):
                for starts, expected in [(LIVE, means), ((36,), states[36])]:
                    require(
                        close(expected, forward(actions, starts)),
                        "independent probability check",
                    )
            estimates = []
            actual = []
            unseen = missed = 0
            evidence = roots[METHODS[method]]
            for s, (a, root) in enumerate(zip(actions, evidence, strict=True)):
                record = next(v for v in root.rows if v.action == a)
                if method in ("pooled", "pooled_uniform", "empirical"):
                    hits = record.hits
                    p = (
                        hits / record.n
                        if method == "empirical"
                        else risk(record.n, hits)
                    )
                elif method in ("first", "any"):
                    hits = record.first + record.early
                    p = record.estimate("first")
                else:
                    hits = record.hits + record.whole
                    p = record.estimate(root.mode)
                estimates.append(p)
                actual.append(hazard(s, a))
                if hits == 0:
                    unseen += 1
                    missed += int(actual[-1] > 0)
            row[method] = Result(
                means,
                states[36],
                st.fmean(r.probes for r in evidence),
                st.fmean(r.tail for r in evidence),
                sum(p > 0 for p in actual),
                missed,
                unseen,
                st.fmean(estimates),
                st.fmean(actual),
                st.fmean((p - q) ** 2 for p, q in zip(estimates, actual, strict=True)),
                sum(
                    a.reward < b.reward - TOL
                    for a, b in zip(states, baseline, strict=True)
                ),
                sum(a != b for a, b in zip(actions, choices["full"], strict=True)),
            )
        yield seed, menu, cap, row


def contrast(rows, method, reference):
    by_seed = defaultdict(list)
    delta = []
    for seed, group in rows:
        difference = group[method].starts.reward - group[reference].starts.reward
        delta.append(difference)
        by_seed[seed].append(difference)
    blocks = [st.fmean(v) for v in by_seed.values()]
    wins = sum(x > TOL for x in delta)
    losses = sum(x < -TOL for x in delta)
    return (
        st.fmean(blocks),
        st.stdev(blocks) / math.sqrt(len(blocks)),
        wins,
        len(delta) - wins - losses,
        losses,
    )


def report(label, menu, cap, rows):
    for method in METHODS:
        items = [group[method] for _, group in rows]

        def loses(group, arm):
            return group[arm].starts.reward < group["full"].starts.reward - TOL

        persist = sum(loses(g, "any") and loses(g, method) for _, g in rows)
        new = sum(not loses(g, "any") and loses(g, method) for _, g in rows)
        base = contrast(rows, method, "full")
        require(persist + new == base[-1], "loss accounting")
        if method == "any" and menu == "both" and label == "history":
            require(base[-1] == 116, "prior losses")

        numbers = (
            *average(x.starts for x in items),
            *average(x.reset for x in items),
            *base,
            persist,
            new,
            *contrast(rows, method, "any"),
            *contrast(rows, method, "uniform"),
            *contrast(rows, method, "first"),
            *contrast(rows, method, "adaptive"),
            st.fmean(x.probes for x in items),
            st.fmean(x.tail for x in items),
            sum(x.risky for x in items),
            sum(x.underestimated for x in items),
            sum(x.unseen for x in items),
            st.fmean(x.predicted for x in items),
            st.fmean(x.actual for x in items),
            math.sqrt(st.fmean(x.square for x in items)),
            sum(x.lower_starts for x in items),
            sum(x.changed for x in items),
        )
        yield (label, menu, cap, method, len(rows), *numbers)


def summary():
    old = decisions()
    for label, starts in [("history", HISTORY), ("fresh", FRESH)]:
        combined = defaultdict(list)
        for first in starts:
            individual = defaultdict(list)
            for seed, menu, cap, row in review(first, old):
                for key in ((menu, cap), ("both", "both")):
                    individual[key].append((seed, row))
                    combined[key].append((seed, row))
            for (menu, cap), rows in individual.items():
                yield from report(first, menu, cap, rows)
        for (menu, cap), rows in combined.items():
            yield from report(label, menu, cap, rows)


def comparison_columns(name):
    return [f"{name}_{k}" for k in ("delta", "se", "wins", "ties", "losses")]


def main():
    names = [
        "phase",
        "menu",
        "cap",
        "method",
        "pairs",
        *Scores._fields,
        *["reset_" + k for k in Scores._fields],
        *comparison_columns("full"),
        "persist",
        "new",
        *(
            col
            for arm in ("any", "uniform", "first", "adaptive")
            for col in comparison_columns(arm)
        ),
        "probes",
        "discarded",
        "positive_risk",
        "unobserved_risky",
        "clean_samples",
        "predicted",
        "actual",
        "risk_rmse",
        "lower_starts",
        "changes",
    ]
    print(*names, sep="\t")
    for row in summary():
        require(len(row) == len(names), "columns")
        print(*(f"{v:.9f}" if isinstance(v, float) else v for v in row), sep="\t")


if __name__ == "__main__":
    main()
