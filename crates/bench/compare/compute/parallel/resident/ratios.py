"""Exact descriptive timing screen over all eight resident processes.

The unit of latency is one paired request. Throughput uses sums over batches.
A process also contributes a total-time ratio for both services. Only the
ratio of pooled marginal p95 times enters the tail gate. The p95 of paired
ratios and the p95 of input medians are descriptive. Work and elapsed totals include
every measured repetition. Logical expansions require the separate trace audit.

Recovery is per shape and budget, charging setup once per process against mean
request savings. Queue shares the capture plan. Its scope is inside each timer.
For the other two contrasts, capture alone omits preparation. The upper cost
charges both grids' joint preparation plus capture, ignoring any preparation
saved on the comparator. It excludes first use and shared model loading.
These alternative uses of the same setup cannot be added across contrasts.
"""

from fractions import Fraction
from itertools import product
from math import ceil

if __package__:
    from .order import BASE, BUDGETS, CONTRASTS, LIMIT, MODES, SHAPES
else:
    from order import BASE, BUDGETS, CONTRASTS, LIMIT, MODES, SHAPES

PROCESSES = range(8)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(row, field, minimum=0):
    value = row.get(field)
    _require(type(value) is int and value >= minimum, f"invalid {field}")
    return value


def _median(values):
    values = sorted(values)
    n = len(values)
    return Fraction(values[(n - 1) // 2] + values[n // 2], 2)


def _p95(values):
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]


def _input_p95(values):
    # The list runs through the same ordered starts in each process.
    width = len(values) // len(PROCESSES)
    return _p95([_median(values[i::width]) for i in range(width)])


def _plans(setups):
    _require(len(setups) == len(PROCESSES), "expected eight process setups")
    plans = {}
    for p, row in enumerate(setups):
        _require(
            row.get("type") == "READY"
            and row.get("math") == "winograd"
            and _number(row, "roots") == LIMIT
            and isinstance(row.get("plans"), list)
            and len(row["plans"]) == len(SHAPES),
            "invalid setup",
        )
        accounted = _number(row, "load_ns", 1)
        for n, plan in zip(SHAPES, row["plans"], strict=True):
            _require(_number(plan, "n") == n, "wrong plan order")
            _number(plan, "inference_bytes", 1)
            _number(plan, "eager_bytes", 1)
            for key in ("predict_ns", "prepare_ns", "capture_ns"):
                accounted += _number(plan, key, 1)
            plans[n, p] = plan
        _require(accounted <= _number(row, "setup_ns", 1), "overlapping setup times")
    return plans


def _requests(rows):
    indexed = {}
    buffers = {}
    for row in rows:
        p, start = _number(row, "process"), _number(row, "start")
        n, b = _number(row, "n"), _number(row, "budget")
        mode = row.get("mode")
        _require(
            p in PROCESSES
            and n in SHAPES
            and b in BUDGETS
            and mode in MODES
            and start in range(BASE, LIMIT, n)
            and row.get("phase", "time") == "time"
            and row.get("audit", False) is False
            and row.get("warm", False) is False,
            "unregistered timing request",
        )
        key = n, b, mode, p, start
        _require(key not in indexed, f"duplicate request {key}")
        indexed[key] = row
        _require(
            _number(row, "waves") == b + 1 and _number(row, "physical") == n * (b + 1),
            "wrong executed work",
        )
        duration = _number(row, "ns", 1)
        prefix = _number(row, "root_ns", 1) + _number(row, "prepare_ns")
        tail = _number(row, "host_tail_ns")
        extra = _number(row, "host_tail_waves")
        _require(
            extra <= b
            and bool(extra) == bool(tail)
            and (mode == "host" or not extra)
            and prefix + tail < duration,
            "inconsistent stages or host tail",
        )
        if mode == "host":
            _require(
                "tree_bytes" in row
                and row["tree_bytes"] is None
                and "workspace_bytes" in row
                and row["workspace_bytes"] is None,
                "host device storage",
            )
        else:
            tree = _number(row, "tree_bytes", 1)
            space = _number(row, "workspace_bytes", tree)
            _require(
                buffers.setdefault((n, b, start), (tree, space)) == (tree, space),
                "inconsistent resident storage",
            )
    expected = sum(len(range(BASE, LIMIT, n)) for n in SHAPES)
    expected *= len(BUDGETS) * len(MODES) * len(PROCESSES)
    _require(len(indexed) == expected, "incomplete measurement grid")
    return indexed


def _timing(n, budget, mode, cells, plans):
    sample = [
        cells[n, budget, mode, p, s] for p in PROCESSES for s in range(BASE, LIMIT, n)
    ]
    sizes = [
        plans[n, p]["eager_bytes" if mode == "eager" else "inference_bytes"]
        for p in PROCESSES
        if mode != "host"
    ]
    times = [r["ns"] for r in sample]
    storage = [r["workspace_bytes"] for r in sample if mode != "host"]
    trees = [r["tree_bytes"] for r in sample if mode != "host"]
    total = sum(times)
    count = len(sample)
    roots = count * n
    calls = count * (budget + 1)
    waits = 2 if mode == "queue" else budget + 1
    root = sum(r["root_ns"] for r in sample)
    prepare = sum(r["prepare_ns"] for r in sample)
    tails = sum(r["host_tail_ns"] for r in sample)
    tail_waves = sum(r["host_tail_waves"] for r in sample)
    lower = [r["ns"] - r["host_tail_ns"] for r in sample] if mode == "host" else []
    per_second = Fraction(10**9, total)
    return {
        "n": n,
        "budget": budget,
        "mode": mode,
        "requests": count,
        "decisions": roots,
        "total_ns": total,
        "mean_ns": Fraction(total, count),
        "median_ns": _median(times),
        "p95_ns": _p95(times),
        "input_median_p95_ns": _input_p95(times),
        "root_mean_ns": Fraction(root, count),
        "prepare_mean_ns": Fraction(prepare, count),
        "remainder_mean_ns": Fraction(total - root - prepare, count),
        "requests_per_s": count * per_second,
        "decisions_per_s": roots * per_second,
        "visits_per_s": roots * budget * per_second,
        "physical_rows_per_s": n * calls * per_second,
        "calls_per_request": budget + 1,
        "physical_per_request": n * (budget + 1),
        "waits_per_request": waits,
        "total_waits": count * waits,
        "tree_bytes": max(trees, default=None),
        "tree_min_bytes": min(trees, default=None),
        "workspace_bytes": max(storage, default=None),
        "workspace_min_bytes": min(storage, default=None),
        "plan_bytes_min": min(sizes, default=None),
        "plan_bytes_max": max(sizes, default=None),
        "host_tail_waves": tail_waves,
        "host_tail_ns": tails,
        "host_lower_total_ns": total - tails if lower else None,
        "host_lower_total_waits": calls - tail_waves if lower else None,
        "host_lower_median_ns": _median(lower) if lower else None,
        "host_lower_p95_ns": _p95(lower) if lower else None,
        "host_lower_input_median_p95_ns": _input_p95(lower) if lower else None,
        "host_lower_decisions_per_s": Fraction(roots * 10**9, sum(lower))
        if lower
        else None,
    }


def _ratios(n, left, right):
    matched = [Fraction(a, b) for a, b in zip(left, right, strict=True)]
    total = Fraction(sum(left), sum(right))
    return {
        "ratio": _median(matched) if n == 1 else total,
        "total_ratio": total,
        "paired_ratio_p95": _p95(matched),
    }, matched


def _cost(requests, left_ns, right_ns, lower_ns, capture, bound):
    saved = Fraction(right_ns - left_ns, requests)
    lower = Fraction(lower_ns - left_ns, requests) if lower_ns is not None else None
    return {
        "mean_saved_ns": saved,
        "capture_cost_ns": capture,
        "setup_bound_ns": bound,
        "capture_requests": ceil(capture / saved) if saved > 0 else None,
        "recovery_bound_requests": ceil(bound / saved) if saved > 0 else None,
        "host_lower_mean_saved_ns": lower,
        "host_lower_recovery_bound_requests": ceil(bound / lower)
        if lower is not None and lower > 0
        else None,
    }


def _process(key, p, cells, plan):
    n, budget, left, right = key
    starts = range(BASE, LIMIT, n)
    a = [cells[n, budget, left, p, s]["ns"] for s in starts]
    refs = [cells[n, budget, right, p, s] for s in starts]
    b = [r["ns"] for r in refs]
    lower = [r["ns"] - r["host_tail_ns"] for r in refs] if right == "host" else []
    capture = plan["capture_ns"] if right != "capture" else 0
    bound = capture + plan["prepare_ns"] if right != "capture" else 0
    lower_ns = sum(lower) if lower else None
    metrics, paired = _ratios(n, a, b)
    adjusted, paired_lower = (
        _ratios(n, a, lower) if lower else ({k: None for k in metrics}, [])
    )
    return (
        {
            "n": n,
            "budget": budget,
            "left": left,
            "right": right,
            "process": p,
            "requests": len(a),
            "left_ns": sum(a),
            "right_ns": sum(b),
            **metrics,
            "host_tail_waves": sum(r["host_tail_waves"] for r in refs),
            "host_lower_ns": lower_ns,
            **{"host_lower_" + k: v for k, v in adjusted.items()},
            **_cost(len(a), sum(a), sum(b), lower_ns, capture, bound),
        },
        paired,
        paired_lower,
    )


def _screen(pairs, matched, a, b, prefix=""):
    ratios = [r[prefix + "ratio"] for r in pairs]
    totals = [r[prefix + "total_ratio"] for r in pairs]
    total = Fraction(a["total_ns"], b[prefix + "total_ns"])
    p95 = Fraction(a["p95_ns"], b[prefix + "p95_ns"])
    middle = _median(ratios)
    middle_total = _median(totals)
    total_median_ok = middle_total <= Fraction(9, 10)
    totals_all_faster = max(totals) < 1
    total_ok = total <= Fraction(9, 10)
    center_ok = middle <= Fraction(9, 10)
    all_faster = max(ratios) < 1
    tail_ok = p95 <= Fraction(21, 20)
    return {
        "min_ratio": min(ratios),
        "median_ratio": middle,
        "max_ratio": max(ratios),
        "p95_ratio": p95,
        "median_ok": center_ok,
        "all_faster": all_faster,
        "p95_ok": tail_ok,
        "min_total_ratio": min(totals),
        "median_total_ratio": middle_total,
        "max_total_ratio": max(totals),
        "total_ratio": total,
        "total_median_ok": total_median_ok,
        "totals_all_faster": totals_all_faster,
        "total_ok": total_ok,
        "paired_ratio_p95": _p95(matched),
        "input_median_ratio_p95": _input_p95(matched),
        "speed": center_ok
        and all_faster
        and tail_ok
        and total_median_ok
        and totals_all_faster
        and total_ok,
    }


def _gate(key, pairs, matched, adjusted, summary, valid):
    n, budget, left, right = key
    a = summary[n, budget, left]
    b = summary[n, budget, right]
    padded = _screen(pairs, matched, a, b)
    lower = {k: None for k in padded}
    if right == "host":
        lower = _screen(pairs, adjusted, a, b, "host_lower_")
    padded_speed = padded.pop("speed")
    lower_speed = lower.pop("speed")
    speed = padded_speed and (right != "host" or lower_speed)

    def mean(field):
        return Fraction(sum(row[field] for row in pairs), len(pairs))

    return {
        "n": n,
        "budget": budget,
        "left": left,
        "right": right,
        "processes": len(pairs),
        **padded,
        "padded_speed": padded_speed,
        **{"host_lower_" + k: v for k, v in lower.items()},
        "host_lower_speed": lower_speed,
        "speed": speed,
        "valid": valid,
        "passed": valid and speed,
        **_cost(
            a["requests"],
            a["total_ns"],
            b["total_ns"],
            b["host_lower_total_ns"],
            mean("capture_cost_ns"),
            mean("setup_bound_ns"),
        ),
    }


def tables(rows, setups, valid) -> dict[str, list[dict]]:
    """Aggregate measured requests. Decision validity comes from the separate audit."""
    cells = _requests(rows)
    plans = _plans(setups)
    keys = [(n, b, *pair) for n, b, pair in product(SHAPES, BUDGETS, CONTRASTS)]
    _require(
        valid.keys() == set(keys)
        and all(type(v) is bool for v in valid.values())
        and all(type(k[0]) is type(k[1]) is int for k in valid),
        "decision gates",
    )
    timing = {
        key: _timing(*key, cells, plans) for key in product(SHAPES, BUDGETS, MODES)
    }
    processes, gates = [], {}
    for key in keys:
        pair, matched, adjusted = [], [], []
        for p in PROCESSES:
            row, raw, lower = _process(key, p, cells, plans[key[0], p])
            pair.append(row)
            matched.extend(raw)
            adjusted.extend(lower)
        processes.extend(pair)
        gates[key] = _gate(key, pair, matched, adjusted, timing, valid[key])
    for (n, _, left, right), gate in gates.items():
        gate["both_budgets"] = all(gates[n, b, left, right]["passed"] for b in BUDGETS)
    return {
        "timing.tsv": list(timing.values()),
        "pairs.tsv": processes,
        "gates.tsv": list(gates.values()),
    }
