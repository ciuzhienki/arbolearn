"""Recover every menu, return, and action metric independently of the Rust worker."""

import math
import statistics as st
import struct
import sys
from functools import cache
from itertools import combinations
from typing import NamedTuple

from records import (
    ADAPTIVE,
    BUDGETS,
    FIXED,
    HERE,
    LOSSES,
    RULES,
    TABLES,
    TASKS,
    checkpoints,
    coefficients,
    require,
    scope,
)

sys.path.insert(0, str(HERE.parents[1]))

from training.quality.refresh.decisions.review import decisions
from training.quality.refresh.periods.review import oracle, score
from training.quality.refresh.review import evaluate


class Outcome(NamedTuple):
    mean: float
    start: float
    regret: float
    concordance: float
    optimal: float
    gap_mae: float
    actions: bytes


class Run(NamedTuple):
    task: str
    loss: str
    end: int
    outcomes: dict
    weights: dict
    tail: float
    changes: int
    parameters: int
    q_error: float
    ties: int
    extra_resets: int
    affected: int


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def vector(values, n):
    require(len(values) == n and all(map(finite, values)), "invalid numeric vector")


def checkpoint_bytes(task, name):
    """Count the bytes in the serialized state, including the four-byte tag."""
    _, live, truth = oracle(task)
    d = (len(truth) + 1) * 127 + max(map(len, truth)) * 128
    header = 4 + 8 * 8
    if name in FIXED:
        return header + 8 * d
    pairs = sum(math.comb(len(truth[s]), 2) for s in live)
    return header + 8 * (d + len(live)) + pairs * (1 if name.endswith("stable") else 16)


def decode(bits, menus):
    count = sum(map(len, menus))
    require(
        len(bits) == count and all(type(x) is int and 0 <= x < 2**32 for x in bits),
        "invalid f32",
    )
    values = struct.unpack(f"<{count}f", struct.pack(f"<{count}I", *bits))
    require(all(map(math.isfinite, values)), "nonfinite prediction")
    cursor = iter(values)
    return [[next(cursor) for _ in menu] for menu in menus]


def teacher(points):
    rows = []
    for frames in zip(*points, strict=True):
        values = []
        for seq in zip(*frames, strict=True):
            total = 0
            for x in seq:
                total += x
            values.append(total / len(seq))
        rows.append(values)
    return rows


@cache
def returns(task, policy):
    if task == "cliff":
        values = evaluate(policy)[0]
        return st.fmean(values), values[36]
    result = score(task, tuple(policy))
    return result["mean"], result["start"]


def policy(task, menus, truth, q, quality):
    aligned = list(zip(q, truth, strict=True))
    actions = bytes(
        menu[row.index(max(row))] for menu, row in zip(menus, q, strict=True)
    )
    mean, start = returns(task, actions)
    require(
        set(quality) == {"mean", "start", "q_rmse"}
        and all(map(finite, quality.values())),
        "invalid quality",
    )
    require(
        max(abs(quality["mean"] - mean), abs(quality["start"] - start)) < 1e-9,
        "policy return",
    )
    squared = math.fsum(
        (x - y) ** 2
        for row, target in aligned
        for x, y in zip(row, target, strict=True)
    )
    rmse = math.sqrt(squared / TASKS[task])
    require(abs(quality["q_rmse"] - rmse) < 3e-9, "action value error")
    metrics = decisions(aligned)
    return Outcome(
        mean,
        start,
        metrics["regret"],
        metrics["concordance"],
        metrics["optimal"],
        metrics["gap_mae"],
        actions,
    )


def reversal(previous, current):
    changes = pairs = 0
    for before, after in zip(previous, current, strict=True):
        for i, j in combinations(range(len(before)), 2):
            pairs += 1
            changes += (before[i] >= before[j]) != (after[i] >= after[j])
    return changes, pairs


def evidence(points, current):
    """The weighted rules see only earlier gaps and the current top two actions."""
    plain, shifted = [], []
    for index, q in enumerate(current):
        if len(q) < 2:
            continue
        i, j = sorted(range(len(q)), key=q.__getitem__, reverse=True)[:2]
        history = [old[index][i] - old[index][j] for old in points]
        gap = q[i] - q[j]
        center = st.fmean(history)
        variance = math.fsum((v - center) ** 2 for v in history) / (len(history) - 1)
        base = gap**2 + variance
        shifted_base = base + (gap - center) ** 2
        plain.append(gap**2 / base if base else 0)
        shifted.append(gap**2 / shifted_base if shifted_base else 0)
    return st.fmean(plain), st.fmean(shifted)


def schedules(points):
    require(len(points) == 9, "nine reads required")
    traces = {name: [] for name in (*FIXED, *ADAPTIVE, "neutral", "surprise")}
    total = 0.0
    exact = ties = extra = last = 0
    for k, current in enumerate(points):
        reset = False
        if k:
            changed, pairs = reversal(points[k - 1], current)
            now = changed / pairs
            # Match the worker's order of additions. Also check the exact rational tie predicate.
            if k > 1:
                reset = now > total / (k - 1)
                tie = changed * (k - 1) == exact
                ties += int(tie)
                extra += int(reset and tie)
                require(
                    tie or reset == (changed * (k - 1) > exact), "unstable comparison"
                )
                if changed * (k - 1) > exact:
                    last = k
            total += now
            exact += changed
        confidence, surprise = evidence(points[:k], current) if k >= 2 else (1, 1)
        for name, trace in traces.items():
            mass = trace[-1][1] if trace else 0
            incoming = 1
            if name.startswith("ema") and k:
                incoming = 1 / int(name[-1])
                mass = 1 - incoming
            elif name.startswith("swa") and k < 9 - int(name[-1]):
                incoming = 0
            elif name == "stable" and reset:
                mass = 0
            elif name == "confidence":
                incoming = confidence
            elif name == "neutral":
                incoming = confidence if k >= 2 else 0.5
            elif name == "surprise":
                incoming = surprise
            trace.append([incoming, mass + incoming])
    affected = int(traces["stable"][-1][1] != 9 - last)
    return traces, (ties, extra, affected)


def projections(points, row, weights):
    vector(row["projections"], 2)
    for j, target in enumerate(row["projections"]):
        calculated = math.fsum(
            w * frame["projections"][j]
            for w, frame in zip(weights, points, strict=True)
        )
        require(abs(target - calculated) < 1e-8, "model projections")


def read_window(task, loss, info, window, end, own, peer, plan):
    _, live, truth = oracle(task)
    for menu, actions in zip(info["legal"], truth, strict=True):
        require(
            all(type(a) is int for a in menu)
            and sorted(menu) == list(range(len(actions))),
            "menu",
        )
    menus = [info["legal"][s] for s in live]
    target = [[truth[s][a] for a in info["legal"][s]] for s in live]
    parameters = (len(truth) + 1) * 127 + max(map(len, truth)) * 128
    require(info["parameters"] == parameters, "model dimensions")
    require(
        window["end"] == end and finite(window["tail"]) and window["tail"] >= 0,
        "late loss",
    )
    require(
        type(window["rounded_changes"]) is int
        and 0 <= window["rounded_changes"] <= parameters,
        "rounding count",
    )
    require(
        [record["step"] for record in window["checkpoints"]] == list(checkpoints(end)),
        "checkpoint order",
    )
    outcomes = {}

    def record(name, values, source):
        outcomes[name] = policy(task, menus, target, values, source)

    frames = window["checkpoints"]
    for frame in frames:
        t = frame["step"]
        require(frame["age"] == t % 28, "target age")
        vector(frame["projections"], 2)
        record(str(t), decode(frame["q"], menus), frame["quality"])

    points = frames[:9]
    traces, diagnostics = schedules(own)
    other, _ = schedules(peer)
    for name in ADAPTIVE:
        traces[f"exchange_{name}"] = other[name]
    keys = set(RULES).union(TABLES if plan else ())
    require(set(window["averages"]) == keys, "unexpected readouts")
    weights = {}
    for name in RULES:
        row = window["averages"][name]
        require(row["bytes"] == checkpoint_bytes(task, name), "state length")
        for trace, expected in zip(row["trace"], traces[name], strict=True):
            vector(trace, 2)
            require(
                all(
                    abs(v - target) < 1e-9
                    for v, target in zip(trace, expected, strict=True)
                ),
                "averaging schedule",
            )
        weights[name] = coefficients(row["trace"])
    if plan:
        table = plan["tables"][scope(task, loss, end)]
        weights.update(zip(TABLES, table, strict=True))

    for name, coeffs in weights.items():
        row = window["averages"][name]
        projections(points, row, coeffs)
        record(name, decode(row["q"], menus), row["quality"])

    direct = window["direct"]
    projections(points, direct, [1 / 9] * 9)
    record("direct", decode(direct["q"], menus), direct["quality"])
    record("nine", teacher(own), window["nine"])
    if window["rounded_changes"] == 0:
        require(direct["q"] == window["averages"]["uniform"]["q"], "rounding identity")
    x = decode(direct["q"], menus)
    y = decode(window["averages"]["uniform"]["q"], menus)
    q_error = max(
        abs(a - b)
        for first, second in zip(x, y, strict=True)
        for a, b in zip(first, second, strict=True)
    )
    return Run(
        task,
        loss,
        end,
        outcomes,
        weights,
        window["tail"],
        window["rounded_changes"],
        parameters,
        q_error,
        *diagnostics,
    )


def audit(task, row, plan):
    for loss in LOSSES:
        pair = row["trials"][loss]
        require(len(pair) == 2, "missing paired fit")
        for histories in pair:
            short, long = histories
            early = {f["step"]: f for f in short["checkpoints"]}
            later = {f["step"]: f for f in long["checkpoints"]}
            require(
                all(later[k] == value for k, value in early.items()), "unmatched prefix"
            )

        for end, windows in zip(BUDGETS, zip(*pair, strict=True), strict=True):
            probes = []
            for info, window in zip(row["inputs"], windows, strict=True):
                menus = [m for m in info["legal"] if m]
                probes.append(
                    [decode(f["q"], menus) for f in window["checkpoints"][:9]]
                )
            for i, (info, window) in enumerate(
                zip(row["inputs"], windows, strict=True)
            ):
                yield read_window(
                    task, loss, info, window, end, probes[i], probes[1 - i], plan
                )
