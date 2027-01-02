"""Independent exact prices, forward dynamic programming, and traversal audit."""

from fractions import Fraction as F
from itertools import combinations, product
from math import ceil, floor
from typing import NamedTuple

from prices import UNIT, dot, dual, features, infer, suffix, take

METHODS = ("Zero", "H", "F", "P", "G", "Axis", "Iterate", "Exact")
STOPS = (32, 256, 0)


class Row(NamedTuple):
    p0: int
    p1: int
    trials: int
    root: int
    gain: int
    path: int
    upper: int
    entered: int
    cuts: int
    leaves: int
    pending: int
    peak: int
    checks: int
    failed: int
    greedy: int
    comparisons: int
    hits: int


def require(cond, why):
    if not cond:
        raise ValueError(why)


def params(plan):
    reward = sum(max(x for x, _ in row) for row in plan.stages)
    size = [sum(max(c[j] for _, c in row) for row in plan.stages) for j in range(2)]
    return UNIT * reward, size, features(plan)


def grid(data, rule, k):
    total, size, x = data
    if rule == "H":
        return infer(x, (4, 0, 0))
    if rule == "G":
        return infer(x, (k // 81, k // 9 % 9, k % 9))
    if rule == "F":
        return tuple(
            round(F(total * i, 13 * m)) if m else 0
            for i, m in zip(divmod(k, 27), size, strict=True)
        )
    require(rule == "P", "unknown grid")
    return tuple(round(row[0] * k / 91) for row in x)


def axis(plan, j):
    """All line intersections, including ones below the upper envelope."""
    xs = {F(0)}
    for row in plan.stages:
        for (x, a), (y, b) in combinations(row, 2):
            if a[j] != b[j]:
                xs.add(max(F(), F(UNIT * (x - y), a[j] - b[j])))

    def value(t):
        return t * plan.capacity[j] + sum(
            max(UNIT * x - t * a[j] for x, a in row) for row in plan.stages
        )

    parent = min(xs, key=lambda t: (value(t), t))
    ticks = {k for x in xs for k in (floor(x), ceil(x))}
    return min(ticks, key=lambda t: (value(t), t)), 2 * int(parent.denominator != 1)


def quote(plan, rule, k):
    data = params(plan)
    if rule == "Zero":
        return (0, 0), 0
    if rule == "Axis":
        (x, a), (y, b) = [axis(plan, j) for j in range(2)]
        return (x, y), a + b
    if rule != "Iterate":
        return grid(data, rule, k), 0
    total, size, _ = data
    history = [grid(data, "H", 0)]
    for step in range(1, 9):
        q = history[-1]
        choice = [
            max(row, key=lambda a: UNIT * a[0] - dot(q, a[1]))[1] for row in plan.stages
        ]
        updates = []
        for j, m in enumerate(size):
            change = sum(c[j] for c in choice) - plan.capacity[j]
            updates.append(
                max(0, round(q[j] + F(total * change, step * m * m))) if m else 0
            )
        history.append(tuple(updates))
    return min(history, key=lambda p: dual(plan, p)), 9


def ordering(plan):
    priority = []
    gain = tests = compares = 0
    remaining = plan.capacity
    for row in plan.stages:
        # Count insertion comparisons independently by looking left to the last greater or equal reward in sorted order.
        for i, (reward, _) in enumerate(row):
            compares += min(i, 1 + sum(x < reward for x, _ in row[:i]))
        order = sorted(range(len(row)), key=lambda a: -row[a][0])
        priority.append(order)
        for a in order:
            tests += 1
            after = take(remaining, row[a][1])
            if min(after) >= 0:
                gain += row[a][0]
                remaining = after
                break
    return priority, gain, tests, compares


def midpoint(plan):
    depth = len(plan.stages) // 2
    initial = ordering(plan)[1]
    free = suffix(plan, (0, 0))[depth] // UNIT
    keep = []
    for prefix in product(*plan.stages[:depth]):
        gain = sum(r for r, _ in prefix)
        if gain + free < initial:
            continue
        left = tuple(
            b - sum(c[j] for _, c in prefix) for j, b in enumerate(plan.capacity)
        )
        if min(left) >= 0:
            keep.append((initial - gain, left))
    return keep


def training(plan, rule, revision):
    data = params(plan)
    front = midpoint(plan) if revision else []
    scores = [len(front) if revision else -1]
    for k in range(729):
        p = grid(data, rule, k)
        if not revision:
            scores.append(dual(plan, p))
        else:
            rest = suffix(plan, p)[len(plan.stages) // 2]
            scores.append(
                sum(rest + p[0] * x + p[1] * y < UNIT * gap for gap, (x, y) in front)
            )
    return scores


def exact(plan):
    """Carry the best prefix for every used capacity and count shared states."""
    layer = {(0, 0): (0, 0)}
    entered = checks = failed = hits = 0
    for i, row in enumerate(plan.stages):
        frontier = {}
        entered += len(layer)
        for (x, y), (reward, neg) in layer.items():
            for a, (gain, (u, v)) in enumerate(row):
                checks += 1
                key = x + u, y + v
                if key[0] > plan.capacity[0] or key[1] > plan.capacity[1]:
                    failed += 1
                    continue
                pair = reward + gain, neg * 3 - a
                if key in frontier:
                    hits += int(i + 1 < len(plan.stages))
                    pair = max(pair, frontier[key])
                frontier[key] = pair
        layer = frontier
    value, neg = max(layer.values())
    leaves = checks - failed - (entered - 1) - hits
    return Row(
        0,
        0,
        0,
        -1,
        value,
        -neg,
        value,
        entered,
        0,
        leaves,
        0,
        0,
        checks,
        failed,
        0,
        0,
        hits,
    )


def trace(plan, rule, k):
    """Replay all endpoints together, recursively in priority order implicit in the stack."""
    (p, q), trials = quote(plan, rule, k)
    quotes = ((p, 0), (0, q)) if rule == "Axis" else ((p, q),)
    bounds = [(*v, suffix(plan, v)) for v in quotes]
    raw = min(dual(plan, v) for v in quotes)
    free = suffix(plan, (0, 0))
    order, best, greedy, compares = ordering(plan)
    x, y = plan.capacity
    witness = 0
    for i, actions in enumerate(order):
        for a in actions:
            u, v = plan.stages[i][a][1]
            if x >= u and y >= v:
                witness = witness * 3 + a
                x -= u
                y -= v
                break

    def upper(i, x, y, reward):
        z = free[i]
        for u, v, rest in bounds:
            z = min(z, rest[i] + x * u + y * v)
        return reward + z // UNIT

    stack = [(0, *plan.capacity, 0, 0)]
    entered = cuts = leaves = checks = failed = 0
    peak = 1
    result = []
    for stop in STOPS:
        while stack and (not stop or entered < stop):
            i, x, y, reward, path = stack.pop()
            entered += 1
            if upper(i, x, y, reward) < best:
                cuts += 1
            elif i == len(order):
                leaves += 1
                if (reward, -path) > (best, -witness):
                    best, witness = reward, path
            else:
                for a in reversed(order[i]):
                    gain, (u, v) = plan.stages[i][a]
                    checks += 1
                    if u > x or v > y:
                        failed += 1
                    else:
                        stack.append((i + 1, x - u, y - v, reward + gain, path * 3 + a))
                peak = max(peak, len(stack))
        ceiling = max([best, *(upper(*node[:4]) for node in stack)])
        result.append(
            Row(
                p,
                q,
                trials,
                raw,
                best,
                witness,
                ceiling,
                entered,
                cuts,
                leaves,
                len(stack),
                peak,
                checks,
                failed,
                greedy,
                compares,
                0,
            )
        )
    return result


def audit(plan, models):
    optimum = exact(plan)
    rows = []
    for name in METHODS[:-1]:
        rows.extend(trace(plan, name, models.get(name, 0)))
    for i, row in enumerate(rows):
        initial = rows[i % 3]
        require(
            initial.gain <= row.gain <= optimum.gain <= row.upper <= initial.upper,
            "certificate",
        )
        require(row.entered <= initial.entered, "extra prefixes")
        if i % 3 == 2:
            require(row.path == optimum.path and row.pending == 0, "canonical plan")
        gain, code, left = 0, row.path, plan.capacity
        for menu in reversed(plan.stages):
            code, a = divmod(code, 3)
            reward, cost = menu[a]
            gain += reward
            left = take(left, cost)
        require(code == 0 and min(left) >= 0 and gain == row.gain, "incumbent")
    return rows + [optimum]
