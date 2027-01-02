"""Pair transport audits by original board index, independent of process timing."""

import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "resident"))
import check
import decisions
import transition
from study import compact, require

MODES = ("host", "bridge", "replay", "eager", "capture", "queue")
PAIRS = (
    ("bridge", "host"),
    ("replay", "bridge"),
    ("replay", "host"),
    ("capture", "eager"),
    ("queue", "eager"),
    ("queue", "capture"),
    ("capture", "queue"),
    ("eager", "bridge"),
    ("capture", "replay"),
    ("queue", "replay"),
    ("queue", "host"),
)


def _group(expected, labels):
    require(len(labels) == 128, "wrong label count")
    for i, legal in enumerate(labels):
        require(
            isinstance(legal, dict)
            and 2 <= len(legal) <= (4 if i < 64 else 8)
            and all(
                type(a) is int and 0 <= a < 64 and type(z) is int and -1 <= z <= 1
                for a, z in legal.items()
            ),
            "invalid mover labels",
        )
    remaining = {
        (n, b, m, start)
        for n, b, m in product((1, 32), (32, 128), MODES)
        for start in range(0, 128, max(n, 4))
    }
    groups = defaultdict(dict)
    for row in expected.values():
        n, b, m, start = key = tuple(row[k] for k in ("n", "budget", "mode", "start"))
        require(
            all(type(v) is int for v in (n, b, start))
            and key in remaining
            and row["audit"] is True,
            "duplicate or unexpected audit",
        )
        remaining.remove(key)
        check.check_columns(row, labels)
        waves = row["trace"]
        require(
            len(waves) == b and all(len(w) == n for w in waves), "wrong audit shape"
        )
        group = groups[n, b, 4 if start < 64 else 8, m]
        logical, terminal = n, 0
        for i, lane in enumerate(zip(*waves, strict=True)):
            index = start + i
            out = check.columns(row, i)
            ground = labels[index]
            best = max(ground.values())
            optimal = [a for a, z in ground.items() if z == best]
            value = ground[out["action"][0]]
            events = transition.events(lane)
            trace = tuple(e for e in lane if e is not None)
            ends = {t for t, event in events.items() if event[-1]}
            group[index] = {
                "output": out,
                "trace": trace,
                "events": events,
                "ends": ends,
                "truth": value,
                "regret": best - value,
                "covered": any(out["visits"][a] for a in optimal),
                "target": math.fsum(out["improved"][a] for a in optimal),
                "weighted": math.fsum(
                    out["improved"][a] * z for a, z in ground.items()
                ),
            }
            logical += len(trace)
            terminal += len(ends)
        require(
            row["waves"] == b + 1
            and row["physical"] == n * (b + 1)
            and row["logical"] == logical
            and row["terminal"] == terminal
            and row["padding"] == n * (b + 1) - logical,
            "audit work mismatch",
        )
    require(not remaining, "incomplete transport audits")
    return groups


def _quality(n, budget, mode, empty, batch):
    row = decisions.summary((n, budget, mode), batch)
    estimates = row["logical"] - row["terminal"]
    return {
        "n": n,
        "budget": budget,
        "mode": mode,
        "empty": empty,
        **row,
        "requests": len(batch) // n,
        "coverage": Fraction(row["covered"], len(batch)),
        "weighted_return": math.fsum(x["weighted"] for x in batch.values())
        / len(batch),
        "estimated": estimates,
        "estimated_batch": Fraction(estimates, row["waves"]),
    }


def _compare(left, right):
    differences = Counter()
    peak = {k: 0.0 for k in check.REALS}
    losses = {}
    first = trace_root = visit = None
    for index in sorted(left):
        lhs, rhs = left[index], right[index]
        x, y = lhs["output"], rhs["output"]
        losses[index] = rhs["truth"] - lhs["truth"]
        differences["actions"] += x["action"] != y["action"]
        differences["visits"] += x["visits"] != y["visits"]
        a, b = lhs["events"], rhs["events"]
        differences["rows"] += len(a) != len(b)
        differences["terminal"] += len(lhs["ends"]) != len(rhs["ends"])
        differences["terminal_events"] += len(lhs["ends"] ^ rhs["ends"])
        differences["traces"] += a != b
        if a != b:
            differences["only_left"] += len(a.keys() - b.keys())
            differences["only_right"] += len(b.keys() - a.keys())
            differences["changed_events"] += sum(
                a[t] != b[t] for t in a.keys() & b.keys()
            )
            if trace_root is None:
                trace_root = index
                visit = min(t for t in a.keys() | b.keys() if a.get(t) != b.get(t))
        real_change = False
        for k, old in peak.items():
            if compact(x[k]) != compact(y[k]):
                real_change = True
                delta = max(abs(s - t) for s, t in zip(x[k], y[k], strict=True))
                peak[k] = max(old, delta)
        differences["real_roots"] += real_change
        if first is None and (real_change or x != y or a != b):
            first = index

    fields = ("actions", "visits", "traces", "rows", "terminal")
    discrete = not any(differences[k] for k in fields)
    worst = max(0, max(losses.values()))
    return {
        "roots": len(left),
        **{k: differences[k] for k in fields},
        "terminal_events": differences["terminal_events"],
        "only_left": differences["only_left"],
        "only_right": differences["only_right"],
        "changed_events": differences["changed_events"],
        "real_roots": differences["real_roots"],
        **{k + "_max": v for k, v in peak.items()},
        "better": sum(v < 0 for v in losses.values()),
        "worse": sum(v > 0 for v in losses.values()),
        "severe": sum(v == 2 for v in losses.values()),
        "mean_loss": Fraction(sum(losses.values()), len(left)),
        "worst_loss": worst,
        "worst_root": max(losses, key=losses.get) if worst else None,
        "first_difference": first,
        "first_trace_root": trace_root,
        "first_visit": visit,
        "discrete_identical": discrete,
        "binary_identical": discrete and not differences["real_roots"],
        "equal_return": not any(losses.values()),
    }


def tables(expected, labels):
    """Use one checked audit per request with the exact mover labels in panel order."""
    groups = _group(expected, labels)
    quality, agreement = [], []
    for n, budget, empty in product((1, 32), (32, 128), (4, 8)):
        for mode in MODES:
            quality.append(
                _quality(n, budget, mode, empty, groups[n, budget, empty, mode])
            )
        for left, right in PAIRS:
            agreement.append(
                {
                    "n": n,
                    "budget": budget,
                    "empty": empty,
                    "left": left,
                    "right": right,
                    **_compare(
                        groups[n, budget, empty, left], groups[n, budget, empty, right]
                    ),
                }
            )
    return {"quality": quality, "agreement": agreement}
