"""Reconstruct table widths, terminal exports, and the observable projection."""

import struct
import sys
from functools import lru_cache
from pathlib import Path

import runner

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from single import arithmetic
from window import model
from window.model import require

SEED = 126228760
NAMES = (
    "loss",
    "hidden",
    "prediction",
    "label",
    "slope",
    "gradient",
    "first",
    "second",
    "online",
    "target",
)


def cuts(mode):
    mask = 7 if mode == 9 else mode
    return [cut for i, cut in enumerate(model.CUTS) if mask & (1 << i)]


def widths(mode, rows):
    schedule = []
    for step in range(model.STEPS):
        if mode == 8:
            schedule.append(0)
            continue
        begin = step - step % model.BLOCK
        span, _ = model.choose(rows, begin, "pair", ())
        if not span:
            schedule.append(0)
            continue
        first = step - step % span
        stop = first + span
        for cut in cuts(mode):
            if first < cut <= step:
                first = cut
        count = len(set.union(*(r[1] for r in rows[first:stop])))
        if mode == 9 and step == 31:
            require(count == 1, "padding a non-singleton")
            count = 2
        schedule.append(count)
    return schedule


@lru_cache(maxsize=10)
def layout(mode):
    """Index states by first appearance and reconstruct every ordered table."""
    views, _ = model.features(SEED)
    _, rows = model.replay(SEED, "mix")
    batches = list(model.batches(SEED, "mix"))
    positions = []
    data = bytearray()
    refresh = None
    for block in range(0, model.STEPS, model.BLOCK):
        arm = "cursor" if mode == 8 else "pair"
        span, _ = model.choose(rows, block, arm, ())
        first = block
        while span and first < block + model.BLOCK:
            stop = (first // span + 1) * span
            inputs, ids, starts = {}, [], [0]
            for batch in batches[first:stop]:
                for column in (0, 2):
                    for row in batch:
                        ids.append(inputs.setdefault(row[column], len(inputs)))
                starts.append(len(ids))
            order = list(inputs)
            if first == 31 and mode == 9:
                require(order == [0], "expected stock zero")
                order.append(0)
            data.extend(struct.pack("<4Q", first, len(order), len(ids), len(starts)))
            data.extend(b"".join(views[s] for s in order))
            data.extend(struct.pack(f"<{len(ids) + len(starts)}Q", *ids, *starts))
            if first <= 31 < stop:
                refresh = (max(first, 28) + 1, inputs[0])
            if first in (288, 289):
                positions.append(order)
            first = min((c for c in cuts(mode) if first < c < stop), default=stop)
    return runner.sha(data), refresh, positions


def export(raw):
    """Undo just the transpose of the action head, then widen all weights."""
    values = struct.unpack("<2418f", raw)
    offset = 14 * 127
    head = [values[offset + a * 127 + h] for h in range(127) for a in range(5)]
    return struct.pack("<2418d", *values[:offset], *head, *values[-5:])


def state(final):
    first, second, online, target = final
    return runner.sha(
        struct.pack("<QQ", model.STEPS, model.STEPS)
        + online
        + first
        + second
        + target
        + export(online)
        + export(target)
    )


def after_bias(word, bias):
    value = arithmetic.number(word) + arithmetic.number(bias)
    return arithmetic.rounded(max(0, value))


@lru_cache(maxsize=8)
def projection(raw):
    """Two exact scalar recurrences on the actual observation at update 32."""
    inputs = struct.unpack("<13I", model.features(SEED)[0][0])
    weights = struct.unpack("<2418I", raw)
    out = []
    for j in range(127):
        matrix = weights[j : 13 * 127 : 127]
        bias = weights[13 * 127 + j]
        fused, split = arithmetic.dot(inputs, matrix)
        out.append((after_bias(fused, bias), after_bias(split, bias)))
    return out


def activations(raw):
    require(len(raw) == 4 * 127 * 4, "expected four feature rows")
    return list(struct.iter_unpack("<127I", raw))


def difference(a, b):
    require(len(a) == len(b), "unequal trace lengths")
    out = {}
    for j, component in enumerate(NAMES, 4):
        changed = [
            i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x[j] != y[j]
        ]
        out[component] = (changed[0] if changed else 0, len(changed))
    return out


def equal(a, b):
    left, right = a["footer"], b["footer"]
    p, q = left["projected"], right["projected"]
    if (p is None) != (q is None):
        return False
    if p is not None and p["activation"] != q["activation"]:
        return False
    return left["endpoint"] == right["endpoint"] and all(
        x[4:] == y[4:] for x, y in zip(a["steps"], b["steps"], strict=True)
    )


def attribution(traces):
    """No timing, loss, or rounding direction is assumed by this classification."""
    first = traces[0]
    all_cuts = traces[7]
    groups = all(equal(traces[m], all_cuts if m & 1 else first) for m in range(8))
    earliest = [
        t for t, _ in difference(first["steps"], all_cuts["steps"]).values() if t
    ]
    prefix = bool(earliest) and min(earliest) == 32
    hidden = first["steps"][31][5] != all_cuts["steps"][31][5]
    target = (
        first["footer"]["projected"]["activation"]
        != all_cuts["footer"]["projected"]["activation"]
    )
    singleton = all(
        (trace["steps"][31][3] == 1) == (m in (1, 3, 5, 7))
        for m, trace in enumerate(traces)
    )
    padded = traces[9]["steps"][31][3] == 2 and equal(first, traces[9])
    return {
        "groups": groups,
        "prefix_through_31_first_at_32": prefix,
        "singleton": singleton,
        "online_hidden_changed": hidden,
        "target_hidden_changed": target,
        "padding_restored_trace": padded,
        "singleton_implicated": groups and prefix and singleton and hidden and padded,
    }


def contrasts(traces):
    for i, trace in enumerate(traces):
        yield 0, i, difference(traces[0]["steps"], trace["steps"])
    for bit in (1, 2, 4):
        for i in range(1, 8):
            if not i & bit:
                yield (
                    i,
                    i + bit,
                    difference(traces[i]["steps"], traces[i + bit]["steps"]),
                )
    yield 7, 9, difference(traces[7]["steps"], traces[9]["steps"])
