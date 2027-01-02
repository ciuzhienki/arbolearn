"""Exact descriptive timing comparisons under the transport screen in criteria.md."""

from collections import defaultdict
from fractions import Fraction
from itertools import product
from statistics import median

PAIRS = range(6)
CPU = ("host", "bridge", "replay")
MODES = CPU + ("eager", "capture", "queue")
ONE_FIRST = {0, 3, 4}
CELLS = tuple(product((1, 32), (32, 128), (4, 8)))
PRIMARY = (
    (1, "capture", "replay"),
    (2, "queue", "replay"),
    (2, "queue", "capture"),
    (1, "capture", "queue"),
)
SECONDARY = (
    ("bridge", "host"),
    ("replay", "bridge"),
    ("capture", "eager"),
    ("eager", "bridge"),
    ("capture", "replay"),
    ("queue", "host"),
)
COMPARISONS = PRIMARY + tuple(
    (c, left, right)
    for c in (1, 2)
    for left, right in SECONDARY
    if (c, left, right) not in PRIMARY
)
FIVE = Fraction(95, 100)
TEN = Fraction(90, 100)
TAIL = Fraction(105, 100)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _starts(n, empty):
    first = 0 if empty == 4 else 64
    return range(first, first + 64, 4 if n == 1 else 32)


def _check(row):
    n, b = row["n"], row["budget"]
    elapsed, root, prep, tail, extra = (
        row[k]
        for k in ("ns", "root_ns", "prepare_ns", "host_tail_ns", "host_tail_waves")
    )
    _require(
        all(
            type(v) is int and v >= 0
            for v in (
                n,
                b,
                row["start"],
                elapsed,
                root,
                prep,
                tail,
                extra,
                row["waves"],
                row["physical"],
            )
        )
        and row["waves"] == b + 1
        and row["physical"] == n * (b + 1)
        and root > 0
        and root + prep + tail < elapsed
        and bool(extra) == bool(tail)
        and extra <= b
        and (not extra or row["mode"] in CPU),
        "invalid clocks or work",
    )


def _collect(processes):
    expected = {
        (phase, n, b, start, m)
        for phase in ("warm", "time")
        for n, b, h in CELLS
        for start in _starts(n, h)
        if phase == "time" or start in (0, 64)
        for m in MODES
    }
    _require(len(processes) == 12, "expected six pairs")
    orders, panels = {}, {cell: {} for cell in CELLS}
    for item in processes:
        p, c, slot = item["pair"], item["cores"], item["slot"]
        _require(
            all(type(x) is int for x in (p, c, slot))
            and p in PAIRS
            and slot in (0, 1)
            and c == ((1, 2) if p in ONE_FIRST else (2, 1))[slot]
            and (p, c) not in orders,
            "invalid process assignment",
        )
        records = item["records"]
        keys = [
            (r["phase"], r["n"], r["budget"], r["start"], r["mode"]) for r in records
        ]
        _require(
            len(keys) == len(expected) and set(keys) == expected,
            "missing or duplicate request",
        )
        _require(all(k[0] == "warm" for k in keys[:48]), "misplaced warm request")
        orders[p, c] = keys
        for r, (phase, n, b, s, m) in zip(records, keys, strict=True):
            _check(r)
            if phase == "time":
                panels[n, b, 4 if s < 64 else 8][p, c, m, s] = r
    _require(all(orders[p, 1] == orders[p, 2] for p in PAIRS), "mismatched pair order")
    return panels


def _p95(values):
    return sorted(values)[(95 * len(values) - 1) // 100]


def _timing(blocks, b):
    rows = [r for group in blocks for r in group]
    times = [r["ns"] for r in rows]
    total = sum(times)
    count = len(rows)
    root = sum(r["root_ns"] for r in rows)
    prep = sum(r["prepare_ns"] for r in rows)
    tail = sum(r["host_tail_ns"] for r in rows)
    return {
        "processes": len(blocks),
        "requests": count,
        "total_ns": total,
        "mean_ns": Fraction(total, count),
        "median_ns": median(map(Fraction, times)),
        "p95_ns": _p95(times),
        "max_ns": max(times),
        "root_mean_ns": Fraction(root, count),
        "prepare_mean_ns": Fraction(prep, count),
        "remainder_wave_ns": Fraction(total - root - prep, count * b),
        "tail_waves": sum(r["host_tail_waves"] for r in rows),
        "tail_ns": tail,
        "adjusted_mean_ns": Fraction(total - tail, count),
    }


def _screen(n, blocks):
    ratios, totals, a, b = [], [], [], []
    for x, y, paired in blocks:
        a.extend(x)
        b.extend(y)
        totals.append(Fraction(sum(x), sum(y)))
        ratios.append(median(paired) if n == 1 else totals[-1])
    pooled = Fraction(sum(a), sum(b))
    center = max(median(ratios), median(totals), pooled)
    tail = Fraction(_p95(a), _p95(b))
    faster = sum(r < 1 and t < 1 for r, t in zip(ratios, totals, strict=True))
    aligned = faster == len(blocks)
    return {
        "processes_faster": faster,
        "median_ratio": median(ratios),
        "max_ratio": max(ratios),
        "median_total_ratio": median(totals),
        "max_total_ratio": max(totals),
        "pooled_ratio": pooled,
        "center": center,
        "left_p95_ns": _p95(a),
        "right_p95_ns": _p95(b),
        "p95_ratio": tail,
        "direction": aligned,
        "pass_5": aligned and center <= FIVE and tail <= TAIL,
        "pass_10": aligned and center <= TEN and tail <= TAIL,
    }


def _contrast(n, candidate, reference, adjusted, warn):
    def times(group):
        return [r["ns"] - (r["host_tail_ns"] if adjusted else 0) for r in group]

    blocks = []
    for left, right in zip(candidate, reference, strict=True):
        x, y = times(left), times(right)
        blocks.append((x, y, [Fraction(a, b) for a, b in zip(x, y, strict=True)]))
    omit = [_screen(n, blocks[:p] + blocks[p + 1 :]) for p in PAIRS]
    ratios = [q for _, _, part in blocks for q in part]
    penalties = [a - b for x, y, _ in blocks for a, b in zip(x, y, strict=True)]
    return {
        "adjusted": adjusted,
        "requests": len(penalties),
        "mean_saved_ns": Fraction(-sum(penalties), len(penalties)),
        "slower": sum(d > 0 for d in penalties),
        "over_5": sum(q > TAIL for q in ratios),
        "worst_penalty_ns": max(0, max(penalties)),
        "paired_p95": _p95(ratios),
        "paired_tail_over_5": _p95(ratios) > TAIL,
        "paired_max": max(ratios),
        "tail_warning": warn and _p95(ratios) > TAIL,
        **_screen(n, blocks),
        "omit_pass_5": sum(g["pass_5"] for g in omit),
        "omit_pass_10": sum(g["pass_10"] for g in omit),
        "omit_worst_center": max(g["center"] for g in omit),
        "omit_worst_p95_ratio": max(g["p95_ratio"] for g in omit),
    }


def _placement(data, totals, b):
    reductions, aligned = [], 0
    for p in PAIRS:
        q1, q2, c1, c2 = (
            _timing([data[c, m][p]], b)
            for m, c in product(("queue", "capture"), (1, 2))
        )
        drop = q1["remainder_wave_ns"] - q2["remainder_wave_ns"]
        reduced = drop - c1["remainder_wave_ns"] + c2["remainder_wave_ns"]
        reductions.append(reduced)
        aligned += reduced > 0 and drop > 0 and q2["total_ns"] < q1["total_ns"]

    def average(pairs):
        return sum(reductions[i] for i in pairs) / len(pairs)

    def ratio(c, left, right):
        return Fraction(totals[c, left]["total_ns"], totals[c, right]["total_ns"])

    fields = {
        "aligned_pairs": aligned,
        "gap_reduction_ns": average(PAIRS),
        "single_a_ns": average((0, 2, 4)),
        "single_b_ns": average((1, 3, 5)),
        "one_first_ns": average(ONE_FIRST),
        "two_first_ns": average(set(PAIRS) - ONE_FIRST),
    }
    for c in (1, 2):
        q, cap = totals[c, "queue"], totals[c, "capture"]
        fields[f"gap_{c}_ns"] = q["remainder_wave_ns"] - cap["remainder_wave_ns"]
        fields[f"queue_capture_{c}"] = ratio(c, "queue", "capture")
        fields[f"replay_host_{c}"] = ratio(c, "replay", "host")
    fields["capture_replay_1"] = ratio(1, "capture", "replay")
    fields["queue_replay_2"] = ratio(2, "queue", "replay")
    for mode in ("queue", "capture"):
        one, two = totals[1, mode], totals[2, mode]
        for key in ("mean_ns", "root_mean_ns", "prepare_mean_ns", "remainder_wave_ns"):
            fields[f"{mode}_saved_{key}"] = one[key] - two[key]
    return fields


def _summary(key, cells):
    raw = [rows[0] for rows in cells]

    def successes(field):
        return sum(all(r[field] for r in rows) for rows in cells)

    return {
        **key,
        "cells": len(cells),
        "direction_cells": successes("direction"),
        "pass_5_cells": successes("pass_5"),
        "pass_10_cells": successes("pass_10"),
        "all_5": successes("pass_5") == len(cells),
        "all_10": successes("pass_10") == len(cells),
        "paired_tail_over_5_cells": sum(
            any(r["paired_tail_over_5"] for r in rows) for rows in cells
        ),
        "tail_warning_cells": sum(
            any(r["tail_warning"] for r in rows) for rows in cells
        ),
        "slower": sum(r["slower"] for r in raw),
        "over_5": sum(r["over_5"] for r in raw),
        "worst_penalty_ns": max(r["worst_penalty_ns"] for r in raw),
        "min_mean_saved_ns": min(r["mean_saved_ns"] for r in raw),
        "max_mean_saved_ns": max(r["mean_saved_ns"] for r in raw),
    }


def tables(processes):
    """Summarize complete paired processes in rows for the resident TSV writer."""
    out = {k: [] for k in ("timing", "contrasts", "screen", "placement")}
    groups = defaultdict(list)
    for (n, b, h), panel in _collect(processes).items():
        cell = {"n": n, "budget": b, "empty": h}
        data, totals = {}, {}
        for c, m in product((1, 2), MODES):
            data[c, m] = [[panel[p, c, m, s] for s in _starts(n, h)] for p in PAIRS]
            totals[c, m] = _timing(data[c, m], b)
            out["timing"].append({**cell, "cores": c, "mode": m, **totals[c, m]})
        out["placement"].append({**cell, **_placement(data, totals, b)})
        for c, left, right in COMPARISONS:
            meta = {
                "n": n,
                "cores": c,
                "left": left,
                "right": right,
                "primary": (c, left, right) in PRIMARY,
            }
            variants = (False, True) if left in CPU or right in CPU else (False,)
            rows = [
                _contrast(
                    n, data[c, left], data[c, right], adj, c == 2 and left == "queue"
                )
                for adj in variants
            ]
            groups[tuple(meta.items())].append(rows)
            out["contrasts"].extend({**cell, **meta, **r} for r in rows)
    out["screen"] = [_summary(dict(key), cells) for key, cells in groups.items()]
    return out
