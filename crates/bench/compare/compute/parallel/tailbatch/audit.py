"""Validate a process, its ordered score binary, exact work and six columns."""

import math
import struct
from collections import Counter
from functools import lru_cache

from schedule import BUDGET, WIDTH, boards, d

# isort: split
from resident import transition
from review import natural

WIDTHS = {
    "action": 1,
    "visits": 65,
    "value": 2,
    "improved": 65,
    "policy_value": 2,
    "qvalues": 130,
}
REAL = tuple(WIDTHS)[2:]
WORDS = struct.Struct("<66f")
check = d.check


def nonnegative(x):
    return type(x) is int and x >= 0


def floats(values):
    n = len(values)
    return struct.unpack(f"<{n}d", struct.pack(f"<{n}Q", *values))


@lru_cache(maxsize=256)
def labels(board):
    return boards.wdl(board)


def columns(result, roots):
    for k, n in WIDTHS.items():
        values = result[k]
        check(
            len(values) == WIDTH * n
            and all(nonnegative(x) and x < 2**64 for x in values),
            f"invalid {k}",
        )
    losses = []
    for i, board in enumerate(roots):
        out = {k: result[k][n * i : n * (i + 1)] for k, n in WIDTHS.items()}
        legal = labels(board)
        a, visits = out["action"][0], out["visits"]
        check(
            a in legal and sum(visits) == BUDGET and visits[a] == max(visits),
            "action or budget",
        )
        losses.append(max(legal.values()) - legal[a])
        probs = floats(out["improved"])
        check(min(probs) >= 0 and abs(math.fsum(probs) - 1) <= 1e-4, "policy")
        for k in ("value", "policy_value", "qvalues"):
            pairs = floats(out[k])
            check(
                all(
                    abs(x) <= 1.0001 and x == -y
                    for x, y in zip(pairs[::2], pairs[1::2], strict=True)
                ),
                "player coordinates",
            )
        q = floats(out["qvalues"])[::2]
        check(
            all(j in legal or (visits[j] == probs[j] == q[j] == 0) for j in range(65)),
            "masked slot",
        )
        mean = math.fsum(x * y for x, y in zip(probs, q, strict=True))
        check(abs(mean - floats(out["policy_value"])[0]) <= 1e-4, "policy value")
    return losses


def waves(traces, limited):
    # A row that finishes cannot return. Reconstruct the original request
    # boundaries even if two searches produce different trajectories.
    for j in range(max(map(len, traces))):
        active = [i for i, events in enumerate(traces) if len(events) > j]
        if limited and len(active) == WIDTH:
            yield active[:32], "head"
            yield active[32:], "tail"
        else:
            yield active, "whole"


def trace(calls, roots, visits):
    events = [[] for _ in roots]
    for c in calls:
        for i, *row in c["events"]:
            check(nonnegative(i) and i < WIDTH, "original row")
            events[i].append(row)
    for i, (b, rows) in enumerate(zip(roots, events, strict=True)):
        trace = rows + [None] * (BUDGET - len(rows))
        transition.check(b, trace, visits[65 * i : 65 * (i + 1)])
    return events


def children(events):
    for _, _, a, own, opp, tag, done in events:
        if not done:
            yield transition.successor((own, opp, tag & 1, tag >> 1), a)


def allocations(cache, direct, fixed, plans):
    def descriptor(row):
        n, _stem, _block, workspace, grids = row
        check(
            all(map(nonnegative, row))
            and 1 <= n <= WIDTH
            and workspace > 0
            and grids == 4 * (n * (128 + 2 * 4096 + 66) + 64)
            and plans.setdefault(n, row) == row,
            "changed convolution plan",
        )
        return n

    # This measured cache appends new shapes on first use and never moves a
    # hit. With at most 33 descriptors its 128-entry limit cannot evict a plan.
    check(set(cache) == {"plans", "capacity", "workspace", "private"}, "cache keys")
    check([descriptor(p) for p in cache["plans"]] == list(direct), "direct plans")
    resident = 0
    saved = []
    for p, captured in cache["private"]:
        n = descriptor(p)
        saved.append(n)
        check(captured is (fixed[n] >= 2), "graph status")
        resident += p[3] + p[4]
    check(saved == sorted(fixed), "private slots")
    peak = max(plans[n][3] for n in direct)
    check(cache["capacity"] == WIDTH and cache["workspace"] == peak, "ordinary storage")
    return plans[WIDTH][4] + peak, resident


def scores(raw, offset, call, positions, anchors, fixture):
    n = len(positions)
    size = n * WORDS.size
    check(
        all(nonnegative(call[k]) for k in ("rows", "offset", "bytes", "ns"))
        and (call["rows"], call["offset"], call["bytes"]) == (n, offset, size)
        and (call["ns"] > 0) == (n > 0)
        and offset + size <= len(raw),
        "score span",
    )
    for i, b in enumerate(positions):
        row = WORDS.unpack_from(raw, offset + i * WORDS.size)
        check(all(map(math.isfinite, row)) and abs(row[-1]) <= 1, "score range")
        if fixture:
            own, opp = b[:2]
            v = tuple(((own >> j) & 1) - ((opp >> j) & 1) for j in range(64))
            check(row == (*v, 0.0, sum(v) / 64), "packed row")
        if not call["events"] or (
            i in (0, n // 2, n - 1) and call["mode"] in ("capture", "replay")
        ):
            anchors.setdefault((n, call["mode"], i), (b, row))
    return offset + size


def audit(raw, blob, job, roots, plans, anchors, fixture=False):
    check(
        set(raw)
        == {"pair", "route", "fixture", "replay", "load", "wall", "close", "runs"}
        and raw["fixture"] is fixture
        and raw["replay"] is False
        and all(raw[k] == v for k, v in job.items())
        and all(natural(raw[k]) for k in ("load", "close", "wall"))
        and raw["close"] < raw["wall"],
        "worker identity or times",
    )
    limited = raw["route"] in "DS"
    graph = raw["route"] in "GS"
    fixed, direct = Counter(), {}
    offset, last = 0, raw["load"]
    runs = []
    for letter, block in zip(raw["pair"], raw["runs"], strict=True):
        index = "ABCD".index(letter) * WIDTH
        boards = roots[index : index + WIDTH]
        check(set(block) == {"begin", "end", "cache", "result"}, "delivery keys")
        result = block["result"]
        check(set(result) == {"root", "ready", "calls", *WIDTHS}, "result keys")
        calls = result["calls"]
        root, ready = result["root"], result["ready"]
        begin, end = block["begin"], block["end"]
        check(
            all(map(natural, (begin, end, root, ready)))
            and last <= begin < end <= raw["close"]
            and calls
            and calls[0]["events"] == []
            and calls[0]["ns"] <= root < ready < end - begin
            and sum(c["ns"] for c in calls[1:]) <= end - begin - ready,
            "search clock",
        )
        last = end
        losses = columns(result, boards)
        traces = trace(calls[1:], boards, result["visits"])
        groups = [([], "root"), *waves(traces, limited)]
        start = offset
        counts = Counter()
        previous, prior = 0, ""
        for c, (expected, kind) in zip(calls, groups, strict=True):
            check(
                set(c) == {"events", "mode", "rows", "ns", "offset", "bytes"},
                "call keys",
            )
            check([e[0] for e in c["events"]] == expected, "callback boundary")
            positions = boards if not expected else list(children(c["events"]))
            n = len(positions)
            offset = scores(blob, offset, c, positions, anchors, fixture)
            if not n:
                mode = "skip"
            elif graph and expected and n in (1, 32 if limited else WIDTH):
                fixed[n] += 1
                mode = ("eager", "capture", "replay")[min(fixed[n] - 1, 2)]
            else:
                mode = "direct"
                if n not in direct:
                    counts["first_direct_shapes"] += 1
                    counts["first_direct_ns"] += c["ns"]
                direct[n] = True
            check(c["mode"] == mode, "wrong inference route")
            counts[mode] += 1
            counts["neural_rows"] += n
            counts["full"] += int(kind == "whole" and n == 33)
            counts["splits"] += int(kind == "tail")
            counts["live_splits"] += int(kind == "tail" and n == 1 and previous == 32)
            counts["tail_ones"] += int(kind == "tail" and n == 1)
            counts["other_ones"] += int(kind != "tail" and n == 1)
            if (
                kind == "tail"
                and n == 1
                and previous == 32
                and prior in ("capture", "replay")
                and mode in ("capture", "replay")
            ):
                counts["both_replayed"] += 1
            if expected and n in (1, 32 if limited else WIDTH):
                counts["eligible_ns"] += c["ns"]
            counts["eager_ns"] += c["ns"] if mode == "eager" else 0
            counts["capture_ns"] += c["ns"] if mode == "capture" else 0
            counts["model_ns"] += c["ns"]
            counts["expanded"] += len(expected)
            previous, prior = n, mode
        counts["terminals"] = WIDTH + counts["expanded"] - counts["neural_rows"]
        if fixture:
            check(block["cache"] is None, "fake cache")
            ordinary, extra = 0, 0
        else:
            ordinary, extra = allocations(block["cache"], direct, fixed, plans)
        fields = {k: result[k] for k in WIDTHS}
        runs.append(
            {
                "panel": letter,
                "result": fields,
                "events": traces,
                "loss": losses,
                "digest": d.digest(blob[start:offset]),
                "calls": calls,
                "counts": counts,
                "resident": sorted(n for n, v in fixed.items() if v >= 2),
                "timing": {
                    "begin": begin,
                    "end": end,
                    "root": root,
                    "setup": ready - root,
                    "search": end - begin - ready,
                    "service": end - begin,
                },
                "direct_bytes": ordinary,
                "extra_bytes": extra,
            }
        )
    check(offset == len(blob), "extra score bytes")
    return runs
