"""Fresh replay keys and frozen arrangements. The prior module supplies only generators and arithmetic."""

import csv
import itertools
import math
import struct
import sys
from functools import cache
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slope"))
import audit as reference
from design import (
    INC,
    MASK,
    RATES,
    TASKS,
    aggregate,
    digest,
    draw,
    manifest,
    offer,
    oracle,
    require,
    solve,
    table,
)

sys.path.pop(0)
__all__ = ("digest", "manifest", "reference")

PANEL = {"development": 12, "screen": 24}
DESIGNS = ("main", "small", "deep")
STOPS = (96, 768)
UM, K, H = range(3)
FIRST = 3
LIMIT = 19
G = {"dispatch": (17, "M"), "reserve": (13, "M")}
PLANS = (16, 96, 128, 768)


def seeds():
    seen = []
    inv = pow(INC, -1, 1 << 64)
    groups = {}
    with (HERE / "seeds.tsv").open() as f:
        data = csv.reader(f, delimiter="\t")
        require(
            next(data)
            == ["panel", "task", "offset", "initial", "replay", "layout", "labels"],
            "seed header",
        )
        for panel, n in PANEL.items():
            for task in TASKS:
                group = []
                for i in range(n):
                    p, t, j, m, replay, layout, label = next(data)
                    if label == "-":
                        label = ""
                    require((p, t, int(j)) == (panel, task, i + 1), "history order")
                    require(
                        bool(label) == (panel == "development"), "development table"
                    )
                    keys = tuple(int(x) for x in [m, replay, layout, label] if x)
                    for k, length in zip(keys, [387, 768 * 90, 768 * 89, 96 * 90]):
                        require(0 <= k <= MASK, "seed bounds")
                        start = (k * inv + 1) & MASK
                        seen.append((start, start + length))
                    group.append(keys)
                groups[panel, task] = group
        require(next(data, None) is None, "extra seeds")
    seen.sort()
    require(
        seen[-1][1] <= 2**64 + seen[0][0]
        and all(a[1] <= b[0] for a, b in itertools.pairwise(seen)),
        "stream collision",
    )
    return groups


def settings(task, chosen):
    return {
        "UM": (UM, "M"),
        "U": (UM, "L"),
        "K": (K, "M"),
        "H": (H, "M"),
        "G": G[task],
        "A": chosen,
    }


def decode(code):
    require(FIRST <= code < LIMIT, "Adam code")
    index = code - FIRST
    return (
        "huber" if index >= 8 else "square",
        14 if index % 8 >= 4 else 1,
        RATES[index % 4],
    )


def dates(design, windows):
    if design == "main":
        return sorted(
            set(STOPS) | {t for u, a in windows.values() for t in (u, a) if t}
        )
    return PLANS if design == "small" else STOPS


def schedule(i, task, chosen):
    def rotate(group):
        r = i % len(group)
        return group[r:] + group[:r]

    result = {}
    for design in rotate(DESIGNS):
        codes = (
            range(LIMIT)
            if not chosen
            else {k for k, _ in settings(task, chosen[design]).values()}
        )
        result[design] = rotate(sorted(codes))
    return result


def command(task, keys, chosen, windows):
    def ints(items):
        return ",".join(map(str, items))

    lines = []
    for i, (initial, replay, layout, *_) in enumerate(keys):
        fields = [f"{task} {initial} {replay} {layout}"]
        for design, codes in schedule(i, task, chosen).items():
            fields.append(f"{design}:{ints(codes)}@{ints(dates(design, windows))}")
        lines.append(" ".join(fields) + "\n")
    return "".join(lines).encode()


def permute(seed, t):
    a = list(range(90))
    for k in range(89, 0, -1):
        j = int((k + 1) * draw(seed, t * 89 + 89 - k))
        a[k], a[j] = a[j], a[k]
    return a


def replay(task, keys, row, witness):
    _, seed, layout, *labels = keys
    offers = [offer(task, k // 3, k % 3) for k in range(90)]
    frames = []
    count, reward = [0] * 90, [0.0] * 90
    checksum = 0
    for t in range(768):
        frame = []
        for k, (p, pays) in enumerate(offers):
            y = int(draw(seed, t * 90 + k) < p)
            r = pays[y]
            successor = 2 * (k // 6 + 1) + y if k % 18 < 12 else 31
            raw = int.from_bytes(struct.pack(">d", r), "big")
            checksum = (
                (checksum * 0x100000001B3 + raw) * 0x100000001B3 + successor
            ) & MASK
            count[k] += y
            reward[k] += r
            if witness:
                frame.append((r, successor))
        order = permute(layout, t)
        for k in order:
            checksum = (checksum * 0x100000001B3 + k) & MASK
        if witness:
            frames.append((frame, order))
        if t + 1 in PLANS:
            expected = solve(table(aggregate(reward, count, t + 1), True))[1]
            got = row.planner[t + 1]
            require(
                all(
                    math.isfinite(a) and abs(a - b) < 1e-12
                    for a, b in zip(expected, got, strict=True)
                ),
                "planner",
            )
    require(checksum == row.checksum, "observation or order mismatch")
    clock = 0
    if labels:
        begin = perf_counter_ns()
        count, reward = [0] * 90, [0.0] * 90
        for i in range(96):
            for k, (p, pays) in enumerate(offers):
                y = int(draw(labels[0], i * 90 + k) < p)
                count[k] += y
                reward[k] += pays[y]
        row.labels = aggregate(reward, count, 96)
        clock = perf_counter_ns() - begin
    return frames, clock


@cache
def truth(task, region):
    """Start at unseen positions under either the original law or a new success probability."""
    if region != "shift":
        return oracle.table(task, region)
    n = 24
    opt = [0.0] * (n + 2)
    rows = []
    for i in reversed(range(n)):
        state = 30 + i
        j = 2 * (i // 2 + 1)
        d = 0.95 if state % 6 < 4 else 0.0
        outcomes = []
        q = []
        for a in range(3):
            p, r = oracle.law(task, state, a, True)
            low, high = (1 - p) * d, p * d
            outcomes.append((r, low, high))
            q.append(r + low * opt[j] + high * opt[j + 1])
        opt[i] = max(q)
        loss = tuple(opt[i] - v for v in q)
        order = tuple(
            oracle.orientation(q[a] - q[b]) for a, b in ((0, 1), (0, 2), (1, 2))
        )
        rows.append((i, 3 * state, j, outcomes, loss, order, oracle.best(*q)[1]))
    return tuple(rows)


def policy(q, data):
    metrics = oracle.score(q, data)
    v = math.fsum(oracle.start_values(metrics.actions, data)) / len(data)
    return v, metrics.regret, metrics.optimal, metrics.agreement, metrics.error
