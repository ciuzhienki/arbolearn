"""Independently check the assignment table and recover the cost of each complete schedule."""

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fit import LEVELS, features, sequential
from plan import POOL, SEVERE, require
from readings import EXTRA, controls, domain

LIMIT = POOL * 2
SCALE = 10**9
INTERVENTIONS = ("mean", "adaptive", "progressive", "uncertain", "stop")


def quantize(x):
    y = abs(x * SCALE)
    whole = int(y)
    return (whole + (y - whole >= 0.5)) * (-1 if x < 0 else 1)


def maximize(rows):
    """Build suffix optima for every feasible number of half budgets."""

    tail = {0: (0, ())}
    for values in reversed(rows):
        table = {}
        for level, gain in zip(LEVELS, values, strict=True):
            for subtotal, (future, later) in tail.items():
                used = subtotal + level
                if used > LIMIT:
                    continue
                proposal = gain + future
                if used not in table or proposal > table[used][0]:
                    table[used] = (proposal, (level, *later))
        tail = table
    return tail


def split(scores):
    indices = sorted(range(POOL), key=lambda i: -quantize(scores[i]))
    return tuple(4 if i in indices[:4] else 0 for i in range(POOL))


def verify(pool, budget, weights):
    fields = pool.plans[budget]
    require(len(fields) == 11 + POOL, "invalid plan count")
    times = tuple(map(int, fields[:5]))
    require(min(times) > 0, "missing planner latency")
    logged = [tuple(map(int, digits)) for digits in fields[5:11]]
    rows = []
    inputs = [features(root) for root in pool.inputs]
    for values, item in zip(inputs, fields[11:], strict=True):
        row = (0, *map(int, item.split(",")))
        require(len(row) == 4, "invalid gain profile")
        for i, gain in enumerate(row[1:]):
            coef = weights[7 * i : 7 * (i + 1)]
            exact = sequential(v * w for v, w in zip((1.0, *values), coef, strict=True))
            require(abs(gain - quantize(exact)) <= 1, "gain prediction mismatch")
        rows.append(row)
    learned = maximize(rows)
    target = max(x for x, _ in learned.values()) - quantize(
        POOL * SEVERE[pool.task] / 100
    )
    spend = min(k for k, (gain, _) in learned.items() if gain >= target)
    disagreement = [row[-2] for row in inputs]
    value = [row[-1] for row in inputs]
    rule = maximize(
        [tuple(quantize(x * level / (1 + level)) for level in LEVELS) for x in value]
    )
    plans = [
        learned[LIMIT][1],
        learned[spend][1],
        split(disagreement),
        split(value),
        rule[LIMIT][1],
        rule[spend][1],
    ]
    require(logged == plans, "state assignment mismatch")
    return plans, times, rows


@dataclass
class Choice:
    decisions: list
    use_ns: int
    assign_ns: int

    @property
    def visits(self):
        return sum(x.visits for x in self.decisions)

    @property
    def rows(self):
        return POOL + sum(x.recurrent for x in self.decisions)


def assignments(pool, budget, weights):
    anchor, tuned = controls()[domain(pool.task), budget]
    profiles, times, predictions = verify(pool, budget, weights)
    exact, save, disagree, value, curve, curve_save = profiles
    plan_ns, dis_ns, value_ns, curve_ns, match_ns = times

    def assigned(order, overhead=0):
        moves = []
        time_ns = 0
        for i, level in enumerate(order):
            key = (budget * level // 2, anchor) if level else "zero"
            moves.append(pool.arms[key][i])
            time_ns += pool.elapsed[key][i]
        return Choice(moves, time_ns, overhead)

    def control(name):
        key = budget, name
        return Choice(pool.arms[key], sum(pool.elapsed[key]), 0)

    groups = {
        "zero": assigned([0] * POOL),
        "first": Choice(pool.arms["first"], 0, 0),
        "half": assigned([1] * POOL),
        "anchor": control(anchor),
        "tuned": control(tuned),
        "static": assigned([4] * 4 + [0] * 4),
        "disagree": assigned(disagree, dis_ns),
        "value": assigned(value, value_ns),
        "curve": assigned(curve, curve_ns),
        "curve-save": assigned(curve_save, match_ns),
        "exact": assigned(exact, plan_ns),
        "save": assigned(save, plan_ns),
        "shift-exact": assigned(exact[1:] + exact[:1]),
        "shift-save": assigned(save[1:] + save[:1]),
    }
    for label, method in zip(INTERVENTIONS, EXTRA, strict=True):
        groups[label] = control(method)
    for name, group in groups.items():
        require(group.visits <= POOL * budget, "budget exceeded")
        if name in {
            "zero",
            "first",
            "half",
            "save",
            "curve-save",
            "shift-save",
            "stop",
        }:
            continue
        require(group.visits == POOL * budget, "unspent fixed allowance")
    if pool.task in {"contracts", "stock"}:
        for name, group in groups.items():
            if name != "tuned":
                require(group.rows == POOL + group.visits, "unmatched recurrent rows")
    require(
        groups["save"].visits
        == groups["shift-save"].visits
        == groups["curve-save"].visits,
        "unequal savings schedules",
    )
    return groups, predictions
