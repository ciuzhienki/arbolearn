"""Compare all prefixes and legal priority orders from exact task laws."""

import itertools
import sys
from fractions import Fraction as F
from functools import cache
from pathlib import Path

from operator_q import model, normalized, priorities, require, solve, sweep

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eligibility"))
import law

sys.path.pop(0)

TASKS = ("Lake", "Inventory")
METHODS = ("D", "R", "forward", "reverse")
END = 64
MAX_REGRET = F(1, 100)
MARGIN = F(1, 100)
LIMIT = F(1, 20)
FRACTION = F(4, 5)


def lake(s, a):
    left = s if s % 4 == 0 else s - 1
    right = s if s % 4 == 3 else s + 1
    sides = [left, s + 4 if s < 12 else s, right, s - 4 if s >= 4 else s]
    return [(sides[i % 4], 100 * int(sides[i % 4] == 15)) for i in (a - 1, a, a + 1)]


def inventory(s, a):
    amounts = []
    for units, weight in enumerate((2, 5, 7, 4, 2)):
        stock = s + a
        left = max(0, stock - units)
        cents = (
            (stock - left) * 100
            - 55 * a
            - 15 * left
            - 30 * max(0, units - stock)
            - 20 * int(a > 0)
        )
        amounts.extend([(left, cents)] * weight)
    return amounts


def environment(task):
    sizes = (
        [min(5, 13 - s) for s in range(13)]
        if task
        else [0 if s in (5, 7, 11, 12, 15) else 4 for s in range(16)]
    )
    result = []
    expected = law.outcomes(task)
    require(list(map(len, expected)) == sizes, "legal actions")
    for s, size in enumerate(sizes):
        records = {}
        for a in range(size):
            outcomes = inventory(s, a) if task else lake(s, a)
            require(tuple(outcomes) == expected[s][a], "environment mismatch")
            records[a] = [
                (next_id, F(cents, 100), not sizes[next_id])
                for next_id, cents in outcomes
            ]
        result.append((range(size), records))
    return model(result)


def evaluator(task, mdp):
    @cache
    def value(policy):
        exact = solve(mdp, policy)
        check = law.value(task, policy)
        require(
            max(abs(float(x) - y) for x, y in zip(exact, check, strict=True)) < 1e-9,
            "policy score",
        )
        return exact

    return value


def policy_iteration(mdp, value):
    v = value(None)
    for sweeps in range(1, 129):
        improved, choices = sweep(mdp, v, "D")
        if v == improved:
            require(v == sweep(mdp, v, "R")[0], "fixed value")
            return v, sweeps
        rule = tuple(options[0] if options else -1 for options in choices)
        v = value(rule)
    raise ArithmeticError("policy iteration")


def structural(mdp):
    rows = [item for menu in mdp for item in menu]
    arcs = {(i, j) for i, menu in enumerate(mdp) for r in menu for j, _ in r.other}
    pairs = sum(i < j and (j, i) in arcs for i, j in arcs)
    return (
        sum(bool(menu) for menu in mdp),
        len(rows),
        sum(r.draws for r in rows),
        sum(r.loops for r in rows),
        sum(r.paid_loops for r in rows),
        sum(r.loops == r.draws for r in rows),
        pairs,
    )


def costs(mdp, mode, stop):
    live, actions, sources, *_ = structural(mdp)
    reduced = mode == "R"
    diagonals = sum(item.d > 0 for menu in mdp for item in menu)
    outside = sum(len(item.other) for menu in mdp for item in menu)
    dense = actions * (live + 1)
    full_sparse = actions + outside + diagonals
    sparse = full_sparse - diagonals * int(reduced)
    once = sources + actions * int(reduced)

    def charge(base, size):
        divisions = base + size * int(reduced)
        precomputed = once + 2 * base + 3 * size * int(reduced) + stop * size
        fused = once + (2 + stop) * size
        return divisions, precomputed, fused

    d, work_d, fused_d = charge(dense, dense)
    s, work_s, fused_s = charge(full_sparse, sparse)
    return dense, sparse, once, d, s, fused_d, fused_s, work_d, work_s


def mean(items):
    return sum(items, F(0)) / len(items)


def errors(mdp, orders, mode, regret):
    v = (F(0),) * len(mdp)
    batches = []
    rankings = []
    table = normalized(mdp) if mode == "R" else None
    for _ in range(END):
        v, menus = sweep(mdp, v, mode, table)
        policies = priorities(menus, orders)
        batches.append(tuple(regret(p) for p in policies))
        rankings.append(policies)
    return batches, rankings


def settle(rows):
    last = max(
        (i + 1 for i, row in enumerate(rows) if max(row) > MAX_REGRET), default=0
    )
    return last + 1 if last < len(rows) else None


def compare(base, alternative):
    gains = [a - b for a, b in zip(base, alternative, strict=True)]
    return (
        len(base),
        mean(alternative),
        max(alternative),
        mean(gains),
        min(gains),
        sum(x > 0 for x in gains),
        gains.count(0),
        sum(x < 0 for x in gains),
    )


def affordable(candidate, baseline):
    return candidate <= FRACTION * baseline


def gate(mdp, base, alternative):
    require(len(base) == len(alternative) == END, "prefix count")
    gains = [mean(x) - mean(y) for x, y in zip(base, alternative, strict=True)]
    delta = mean(gains)
    removed = (sum(gains) - max(gains)) / (END - 1)
    good_value = min(delta, removed) > MARGIN
    early, late = settle(base), settle(alternative)
    dense, sparse = False, False
    if early and late:
        *_, d, s = costs(mdp, "D", early)
        *_, r, t = costs(mdp, "R", late)
        dense, sparse = affordable(r, d), affordable(t, s)
    worst = min(
        a - b
        for stop in range(32, END + 1)
        for a, b in zip(base[stop - 1], alternative[stop - 1], strict=True)
    )
    advance = good_value and dense and sparse and worst >= -LIMIT
    return (
        delta,
        removed,
        int(good_value),
        int(dense),
        int(sparse),
        worst,
        int(worst >= -LIMIT),
        int(advance),
    )


def task_screen(task, output):
    name = TASKS[task]
    mdp = environment(task)
    start = law.START[task]
    value = evaluator(task, mdp)
    top, checks = policy_iteration(mdp, value)
    reference = law.optimum(task)[0]
    require(
        max(abs(x - float(y)) for x, y in zip(reference, top, strict=True)) < 1e-9,
        "optimum",
    )
    uniform = value(None)[start]
    chance = top[start] - uniform
    require(chance > 0, "empty task")
    orders = tuple(itertools.permutations(range(max(map(len, mdp)))))
    slope = max(
        sum(p for _, p in item.other) / (1 - item.d) for menu in mdp for item in menu
    )
    ratios = [r.repeat(top) for menu in mdp for r in menu]
    output["tasks"].append(
        (
            name,
            *structural(mdp),
            start,
            uniform,
            top[start],
            len(orders),
            checks,
            checks - 1,
            slope,
            min(ratios),
            max(ratios),
        )
    )

    @cache
    def regret(policy):
        gap = top[start] - value(policy)[start]
        require(gap >= 0, "negative regret")
        return gap / chance

    records, policies = {}, {}
    for k in METHODS:
        records[k], policies[k] = errors(mdp, orders, k, regret)
    fixed = {}
    for mode, series in records.items():
        crossing = settle(series)
        measured = costs(mdp, mode, crossing or END)
        totals = measured[-4:] if crossing else ("-",) * 4
        output["work"].append((name, mode, *measured[:5], crossing or "-", *totals))
        fixed[mode] = mean(list(itertools.chain.from_iterable(series)))
        for n in (1, 2, 4, 8, 16, 32, END, "all"):

            def take(batch, n=n):
                return (
                    list(itertools.chain.from_iterable(batch))
                    if n == "all"
                    else batch[n - 1]
                )

            metrics = compare(take(records["D"]), take(series))
            pairs = set(zip(take(policies["D"]), take(policies[mode]), strict=True))
            output["results"].append((name, mode, n, len(pairs), *metrics))
    better = min(("forward", "reverse"), key=fixed.__getitem__)
    output["gate"].append(
        (
            name,
            better,
            fixed[better] - fixed["R"],
            *gate(mdp, records["D"], records["R"]),
        )
    )
