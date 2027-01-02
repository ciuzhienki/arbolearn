"""Paired coverage contrasts, task bounds and exact changes in severe-loss events."""

import math
import statistics as st
from collections import Counter, defaultdict
from functools import cache

from coverage_data import (
    BLIND,
    GATES,
    NAMES,
    PANELS,
    PATHS,
    TABLES,
    e,
    m,
    require,
    text,
)

Z_TAIL = 0.02 / 720
Z = st.NormalDist().inv_cdf(1 - Z_TAIL)
HARM = 0.01 / 128
N = PANELS["a"] + PANELS["b"]
SEVERE = 0.025
MARGIN = 0.0005
NEURAL = tuple(
    (path, gate) for path in PATHS for gate in (GATES if path != "C3" else GATES[:1])
)


def strong(task):
    return "local" if task == "recovery" else "quadratic"


def contrasts(task):
    reference = strong(task)
    for path, gate in NEURAL:
        key = f"{path}_{gate}_"
        for name in TABLES:
            yield "table", key + "K", f"{path}_{name}"
        yield "average", key + "K", key + "F"
        for name in ("U", "F"):
            yield "reference", key + name, f"{path}_{reference}"
    for path in PATHS[1:]:
        for name in ("K", "U", "F"):
            yield "target", f"{path}_seen_{name}", f"{path}_all_{name}"
    for v in "12":
        c, l, r = "C" + v, "L" + v, "R" + v
        for name in ("W", "F"):
            for first, second in ((l, "C3"), (r, l), (c, r), (r, "C3"), (c, "C3")):
                yield "schedule", f"{first}_all_{name}", f"{second}_all_{name}"
        for first, second in ((r, "C3"), (c, r)):
            yield "reference_change", f"{first}_{reference}", f"{second}_{reference}"


@cache
def extrema(task):
    """All three legal actions are available at every unseen start."""
    rows = e.laws(task, e.MIDPOINTS)

    def solve(op):
        values = [0.0] * 98
        q = []
        for i in reversed(range(96)):
            j = i // 2 * 2 + 2
            g = 0.95 if i % 6 < 4 else 0.0
            scores = tuple(
                a + b * p + g * ((1 - p) * values[j] + p * values[j + 1])
                for p, a, b in rows[3 * i : 3 * i + 3]
            )
            values[i] = op(scores)
            q.append(tuple(values[i] - v for v in scores))
        return st.fmean(values[:96]), tuple(reversed(q))

    best, gaps = solve(max)
    return best - solve(min)[0], gaps


@cache
def block(task, index, actions):
    """Both forward occupation and backward recursion on one six-start context."""
    laws = e.laws(task, e.MIDPOINTS)
    loss = extrema(task)[1]
    values = [0.0] * 8
    regrets = []
    for i in reversed(range(6)):
        k = 6 * index + i
        p, a, b = laws[3 * k + actions[i]]
        j = i // 2 * 2 + 2
        values[i] = a + b * p + 0.95 * ((1 - p) * values[j] + p * values[j + 1])
        regrets.append(loss[k][actions[i]])
    weight = [1.0] * 8
    total = 0.0
    for i, act in enumerate(actions):
        p, a, b = laws[18 * index + 3 * i + act]
        total += weight[i] * (a + b * p)
        j = i // 2 * 2 + 2
        weight[j] += 0.95 * (1 - p) * weight[i]
        weight[j + 1] += 0.95 * p * weight[i]
    require(abs(total - sum(values)) < 1e-12, "forward and backward values")
    return total, values[0] + values[1], sum(regrets), sum(r <= 1e-10 for r in regrets)


def value(task, policy):
    require(len(policy) == 96, "incomplete policy")
    pieces = (block(task, j, policy[6 * j : 6 * j + 6]) for j in range(16))
    return tuple(
        math.fsum(col) / n
        for col, n in zip(zip(*pieces, strict=True), (96, 32, 96, 96), strict=True)
    )


def neural(path, gate, controls, key):
    if path.startswith("L"):
        return {"F": "F", "W": "W"}
    return {
        "K": controls[*key, "C" + path[1], "all"],
        "U": NAMES[0],
        "F": "F",
        "W": "W",
        "tuned": controls[*key, path, gate],
    }


def evaluate(row, controls):
    key = row.task, row.t
    unique = {}
    result = {}

    def add(name, pi):
        if pi not in unique:
            metrics = value(row.task, pi)
            if row.index == 0:
                direct = m.evaluate_gap(row.task, pi)
                require(
                    max(abs(a - b) for a, b in zip(metrics, direct, strict=True))
                    < 1e-12,
                    "reference value",
                )
            unique[pi] = metrics
        result[name] = unique[pi]

    for path, gate in row.outside:
        for name, rule in neural(path, gate, controls, key).items():
            add(f"{path}_{gate}_{name}", row.gap[path, gate, rule])
    for path in PATHS:
        for name in TABLES:
            add(f"{path}_{name}", row.gap[path, name])
    return result


@cache
def upper(k, n):
    require(0 <= k <= n and n > 0, "invalid severe count")
    if k == n:
        return 1.0
    lo, hi = k / n, 1.0
    coefficient = math.log(math.comb(n, k))
    for _ in range(55):
        p = (lo + hi) / 2
        if p == 1:
            return 1.0
        largest = coefficient + k * math.log(p) + (n - k) * math.log1p(-p)
        total = term = 1.0
        for i in range(k, 0, -1):
            term *= i * (1 - p) / ((n - i + 1) * p)
            total += term
            if term < 1e-18:
                break
        if largest + math.log(total) > math.log(Z_TAIL):
            lo = p
        else:
            hi = p
    return hi


def gate(low, high, a, b, loss, gain):
    if high == low:
        return "zero_variance"
    if low > MARGIN and min(a, b) > 0:
        return "gain" if loss < 0.01 else "forward_risk"
    if high < -MARGIN and max(a, b) < 0:
        return "loss" if gain < 0.01 else "reverse_risk"
    if low > -MARGIN and high < MARGIN:
        return "parity" if max(loss, gain) < 0.01 else "risk"
    return "no_useful_gain" if high < MARGIN else "open"


def diff(a, b):
    delta = a - b
    return 0.0 if abs(delta) <= 1e-10 else delta


def summarize_pair(key, values):
    require(len(values) == N and all(map(math.isfinite, values)), "incomplete fit pair")
    wins = sum(x > 0 for x in values)
    losses = sum(x < 0 for x in values)
    down = sum(x <= -SEVERE for x in values)
    up = sum(x >= SEVERE for x in values)
    risk, reverse = upper(down, N), upper(up, N)
    a, b = st.fmean(values[: N // 2]), st.fmean(values[N // 2 :])
    mean = st.fmean(values)
    radius = Z * st.stdev(values) / math.sqrt(N)
    low, high = mean - radius, mean + radius
    span = extrema(key[0])[0]
    wide = span * math.sqrt(2 * math.log(1 / Z_TAIL) / N)
    require(max(map(abs, values)) <= span + 1e-12, "return outside task range")
    outcome = gate(low, high, a, b, risk, reverse)
    interval = (
        *key,
        N,
        mean,
        a,
        b,
        low,
        high,
        max(mean - wide, -span),
        min(mean + wide, span),
        risk,
        reverse,
        outcome,
    )
    ordered = sorted(values)
    worst, best = ordered[0], ordered[-1]
    pw, iw = divmod(values.index(worst), N // 2)
    pb, ib = divmod(values.index(best), N // 2)
    tail = (
        *key,
        wins,
        N - wins - losses,
        losses,
        down,
        up,
        worst,
        BLIND[pw],
        iw,
        best,
        BLIND[pb],
        ib,
        st.fmean(ordered[:103]),
    )
    return interval, tail


def mcnemar(first_only, second_only):
    n = first_only + second_only
    if n == 0:
        return 1.0
    total = term = 1
    for j in range(min(first_only, second_only)):
        term = term * (n - j) // (j + 1)
        total += term
    return min(1.0, (2 * total) / (1 << n))


def harm(key, data, common=False):
    task, _, _, first, second = key

    def events(label):
        path = "C3" if common else label[:2].replace("L", "R")
        comparator = f"{path}_{strong(task)}"
        return [
            diff(y, x) <= -SEVERE
            for y, x in zip(data[label], data[comparator], strict=True)
        ]

    x, y = events(first), events(second)
    paired = Counter(zip(x, y, strict=True))
    plus, minus = paired[True, False], paired[False, True]
    p = mcnemar(plus, minus)
    a = sum(x[: N // 2]) - sum(y[: N // 2])
    b = sum(x[N // 2 :]) - sum(y[N // 2 :])
    require(a + b == plus - minus and len(x) == N, "paired count")
    finding = (
        "descriptive"
        if common
        else ("fewer" if plus < minus else "more")
        if p < HARM
        else "open"
    )
    return (
        *key,
        "full" if common else "matched",
        paired[False, False],
        paired[True, True],
        plus,
        minus,
        a,
        b,
        f"{p:.12g}",
        finding,
    )


def diagnostics(groups):
    yield (
        "task",
        "budget",
        "path",
        "target",
        "fits",
        "second_half",
        "backups",
        "unrestricted_outside",
        "outside_share",
    )
    for key, rows in groups.items():
        for path, mode in rows[0].outside:
            steps = key[1] if not path.startswith("L") else key[1] * int(path[1]) // 3
            total = len(rows) * steps * 20
            unsupported = sum(r.outside[path, mode] for r in rows)
            yield (
                *key,
                path,
                mode,
                len(rows),
                sum(r.side for r in rows),
                total,
                unsupported,
                unsupported / total,
            )


def results(groups, controls):
    matrix = [("task", "budget", "method", "return", "stage_zero", "regret", "optimal")]
    heading = ("task", "budget", "family", "first", "second")
    pairs = [
        (
            *heading,
            "fits",
            "mean",
            "a",
            "b",
            "low",
            "high",
            "bound_low",
            "bound_high",
            "risk",
            "reverse_risk",
            "verdict",
        )
    ]
    tails = [
        (
            *heading,
            "wins",
            "ties",
            "losses",
            "severe",
            "reverse",
            "minimum",
            "panel",
            "index",
            "maximum",
            "best_panel",
            "best_index",
            "worst_103",
        )
    ]
    events = [
        (
            *heading,
            "reference",
            "neither",
            "both",
            "first_only",
            "second_only",
            "change_a",
            "change_b",
            "exact_p",
            "direction",
        )
    ]
    rescue = [
        (
            "task",
            "budget",
            "reference",
            "vs_all_low",
            "vs_table_low",
            "vs_table_a",
            "vs_table_b",
            "harm_reduction",
            "relative_pass",
            "absolute_pass",
        )
    ]
    for key, rows in groups.items():
        require([r.index for r in rows] == list(range(N // 2)) * 2, "panel indices")
        task = key[0]
        values = defaultdict(list)
        metrics = defaultdict(list)
        for row in rows:
            for name, cell in evaluate(row, controls).items():
                values[name].append(cell[0])
                metrics[name].append(cell)
        for name, cells in metrics.items():
            matrix.append((*key, name, *map(st.fmean, zip(*cells, strict=True))))
        intervals = {}
        tests = {}
        for kind, a, b in contrasts(task):
            identifier = (*key, kind, a, b)
            delta = [diff(u, v) for u, v in zip(values[a], values[b], strict=True)]
            pair, bad = summarize_pair(identifier, delta)
            intervals[a, b] = dict(zip(pairs[0], pair, strict=True))
            pairs.append(pair)
            tails.append(bad)
            if kind in ("target", "schedule"):
                event = harm(identifier, values)
                tests[a, b] = dict(zip(events[0], event, strict=True))
                events.append(event)
                if kind == "schedule":
                    events.append(harm(identifier, values, True))
        ref = strong(task)
        target = intervals["C1_seen_K", "C1_all_K"]
        table = intervals["C1_seen_K", "C1_" + ref]
        test = tests["C1_seen_K", "C1_all_K"]
        fewer = (
            test["direction"] == "fewer" and max(test["change_a"], test["change_b"]) < 0
        )
        passed = (
            fewer
            and target["low"] > -MARGIN
            and table["low"] > MARGIN
            and min(table["a"], table["b"]) > 0
            and "zero_variance" not in (target["verdict"], table["verdict"])
        )
        rescue.append(
            (
                *key,
                ref,
                target["low"],
                table["low"],
                table["a"],
                table["b"],
                int(fewer),
                int(passed),
                int(passed and table["risk"] < 0.01),
            )
        )
    require(
        len(pairs) == 361 and len(tails) == 361 and len(events) == 209, "family size"
    )
    return {
        name + ".tsv": text(table)
        for name, table in (
            ("matrix", matrix),
            ("contrasts", pairs),
            ("cases", tails),
            ("harm", events),
            ("rescue", rescue),
            ("targets", diagnostics(groups)),
        )
    }
