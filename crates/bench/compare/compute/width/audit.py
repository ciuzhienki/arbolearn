"""Check both architectures, every menu, each checkpoint, and the shared visit cap."""

import gzip
import math
from dataclasses import dataclass
from itertools import zip_longest

from oracle import WORD, Root, Stream, roots
from plan import BUDGETS, DEFAULT, DRAWS, POOL, POOLED, fixed, jobs, require


@dataclass
class Decision:
    action: int
    mask: int
    tried: int
    visits: int
    recurrent: int
    depth: int
    signal: tuple | None


def snapshot(text, n, action_mask, expected):
    leader, *cells = text.split(",")
    require(len(cells) == n, "missing checkpoint values")
    values, counts = {}, {}
    for i, cell in enumerate(cells):
        if cell == "-":
            continue
        count, q = cell.split(":")
        values[i], counts[i] = float(q), int(count)
        require(
            action_mask & (1 << i) and counts[i] > 0 and math.isfinite(values[i]),
            "invalid checkpoint",
        )
    require(
        int(leader) in counts and sum(counts.values()) == expected, "checkpoint visits"
    )
    return int(leader), values, counts


def compare(old, new, width, span, remaining):
    previous, before, earlier = old
    leader, values, counts = new
    require(
        all(counts.get(i, -1) >= n for i, n in earlier.items()), "visits went backwards"
    )
    rival = max((i for i in values if i != leader), key=values.__getitem__)
    drift = max(abs(before[i] - values[i]) for i in before)
    complete = len(counts) == width
    updated = all(0 < earlier.get(i, 0) < counts[i] for i in (leader, rival))
    least = min(counts[leader], counts[rival])
    floor = max(1e-9, span / (4 * math.sqrt(least)))
    safe = (
        complete
        and updated
        and previous == leader
        and values[leader] - values[rival] > max(floor, drift) * remaining
    )
    gain = max(values.values()) - values[previous] + drift
    return complete, safe, gain


def checkpoints(trace, method, budget, root, menu, counts, action):
    used = sum(counts)
    require(
        len(trace) in ({2, 3} if method == "stop" else {2}), "unexpected read count"
    )
    reads = [
        snapshot(text, root.n, menu, quarter * budget // 4)
        for quarter, text in enumerate(trace, 1)
    ]
    require(
        all(counts[i] >= n for i, n in reads[-1][2].items()), "lost checkpoint visits"
    )
    first = compare(
        reads[0],
        reads[1],
        menu.bit_count(),
        root.forecast_range,
        2 if method == "stop" else 4,
    )
    if method != "stop":
        return first
    if first[1]:
        require(len(trace) == 2 and used == budget // 2, "missed first stop")
    else:
        require(len(trace) == 3, "missing last stop")
        last = compare(reads[1], reads[2], menu.bit_count(), root.forecast_range, 1)
        require(used == (3 * budget // 4 if last[1] else budget), "invalid late stop")
    if used < budget:
        require(reads[-1][0] == action, "changed leader at stop")
    return None


def decision(text, method, budget, root, continuing):
    final, *trace = text.split("|")
    rule, *numbers = final.split(",")
    horizon, action, menu, initial, recurrent, depth, *counts = map(int, numbers)
    interior, cap, expected, width = root.plan(method, budget)
    require(rule == interior and horizon == cap, "allocation or horizon mismatch")
    require(menu.bit_count() == width and 0 < menu < (1 << root.n), "invalid menu")
    require(expected is None or menu == expected, "forecast menu mismatch")
    require(
        len(counts) == root.n and min(counts) >= 0 and 0 <= action < root.n,
        "invalid visits",
    )
    tried = sum(1 << i for i, x in enumerate(counts) if x)
    used = sum(counts)
    require(not tried & ~menu and counts[action] > 0, "untried recommendation")
    require(tried.bit_count() == min(width, used), "incomplete first pass")
    require(
        initial == 1 and 0 < depth <= recurrent <= used, "invalid inference accounting"
    )
    require(not cap or depth <= cap, "depth exceeded")
    require(cap or not continuing or recurrent == used, "lost recurrent row")
    if method in POOLED or method == "stop":
        signal = checkpoints(trace, method, budget, root, menu, counts, action)
    else:
        require(not trace, "unexpected checkpoint")
        target = {"half": budget // 2, "three-quarters": 3 * budget // 4}.get(
            method, budget
        )
        require(used == target, "invalid fixed budget")
        signal = None
    return Decision(action, menu, tried, used, recurrent, depth, signal)


def pooled(method, budget, decisions):
    require(sum(x.visits for x in decisions) == budget * POOL, "unexpected pool total")
    order = list(range(POOL))
    if method not in {"even", "split"}:

        def priority(i):
            complete, stable, gain = decisions[i].signal
            return complete, stable and method != "gain", -gain

        order.sort(key=priority)
    for rank, i in enumerate(order):
        target = (
            budget if method == "even" else (3 if rank < POOL // 2 else 1) * budget // 2
        )
        require(decisions[i].visits == target, "incorrect pool distribution")


def matched(data, budget):
    fixed_at = {budget: DEFAULT, budget // 2: "half", 3 * budget // 4: "three-quarters"}
    rows = []
    for i in range(POOL):
        other = data["stop"][(i + 1) % POOL].visits
        rows.append(data[fixed_at[other]][i])
    return rows


def strip_clock(line):
    require(line is not None and line.endswith("\n"), "missing record")
    parts = line.rstrip("\n").split("\t")
    clock = None
    if parts[0] in {"P", "D"}:
        clock = int(parts.pop(4 if parts[0] == "P" else 3))
        require(clock > 0, "invalid elapsed time")
    return parts, clock


def pairs(one, two):
    for i, (a, b) in enumerate(zip_longest(one, two), 1):
        row, first = strip_clock(a)
        copy, second = strip_clock(b)
        require(row == copy, f"architectures differ on row {i}")
        yield row, (first, second)


def order(task):
    return [
        "drawn",
        "drawn-adaptive",
        "adaptive",
        "entropy",
        "uncertain",
        "progressive",
        "depth",
        "allocation",
        "stop",
        "half",
        "three-quarters",
        "even",
        "split",
        "gain",
        "joint",
        "bounded",
        *fixed(task),
    ]


@dataclass
class Batch:
    task: str
    number: int
    budget: int
    inputs: list
    decisions: dict
    latency: dict
    fit: tuple


def read_pool(rows, task, number, seed):
    header, fit = next(rows)
    require(
        header == ["P", task, str(number), str(seed), str(DRAWS[task])],
        "pool identity or training cost",
    )
    inputs = [Root.read(next(rows)[0], ref) for ref in roots(task, seed)]
    shuffle = Stream(WORD ^ seed)
    for budget in BUDGETS:
        methods = order(task)
        shuffle.shuffle(methods)
        data, latency = {}, {}
        for method in methods:
            row, elapsed = next(rows)
            require(
                row[:3] == ["D", str(budget), method] and len(row) == 3 + POOL,
                "missing or displaced method",
            )
            try:
                results = [
                    decision(cell, method, budget, root, task in {"contracts", "stock"})
                    for cell, root in zip(row[3:], inputs, strict=True)
                ]
                if method in POOLED:
                    pooled(method, budget, results)
            except ValueError as error:
                raise ValueError(
                    f"{task} {number} {budget} {method} {error}"
                ) from error
            data[method], latency[method] = results, elapsed
        data["matched"] = matched(data, budget)
        yield Batch(task, number, budget, inputs, data, latency, fit)


def batches(records, salts, panel):
    with (
        gzip.open(records / f"aarch64-{panel}.tsv.gz", "rt", encoding="ascii") as arm,
        gzip.open(records / f"x86_64-{panel}.tsv.gz", "rt", encoding="ascii") as x86,
    ):
        rows = pairs(arm, x86)
        for task, number, seed in jobs(salts, panel):
            yield from read_pool(rows, task, number, seed)
        require(next(rows, None) is None, "extra pool")
