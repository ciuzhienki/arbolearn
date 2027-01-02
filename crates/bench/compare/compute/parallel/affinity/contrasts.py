"""Paired CPU affinity screen. See analysis.md for units and thresholds."""

from fractions import Fraction
from itertools import product
from operator import itemgetter
from statistics import median

PAIRS = range(8)
FIRST = "SDDSDSSD"
PLACEMENT = "AABBBBAA"
MODES = ("host", "eager", "capture", "queue")
COMPARISONS = (
    ("queue", "capture"),
    ("capture", "eager"),
    ("queue", "host"),
    ("capture", "host"),
)
SIZES = {1: 8, 32: 4}
BUDGETS = (32, 128)
LIMIT = Fraction(9, 10)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _index(processes):
    _require(len(processes) == 16, "expected eight process pairs")
    panels = {(n, b): {} for n, b in product(SIZES, BUDGETS)}
    orders, starts = {}, {}
    for item in processes:
        p, slot, c = item["pair"], item["slot"], item["cores"]
        _require(
            all(type(x) is int for x in (p, slot, c))
            and p in PAIRS
            and slot in (0, 1)
            and c == ((1, 2) if FIRST[p] == "S" else (2, 1))[slot],
            "unexpected affinity order",
        )
        order = []
        for row in item["records"]:
            if row["phase"] == "warm":
                continue
            n, b, m, s = row["n"], row["budget"], row["mode"], row["start"]
            _require(
                row["phase"] == "time"
                and all(type(x) is int for x in (n, b, s))
                and (n, b) in panels
                and m in MODES,
                "unregistered timed request",
            )
            ns, root, prep = row["ns"], row["root_ns"], row["prepare_ns"]
            tail = row["host_tail_ns"]
            _require(
                all(type(x) is int and x >= 0 for x in (ns, root, prep, tail))
                and root > 0
                and (not tail or m == "host")
                and ns > root + prep + tail,
                "invalid timings",
            )
            block = panels[n, b].setdefault((p, c, m), {})
            _require(s not in block, "duplicate start")
            block[s] = row
            order.append((n, b, m, s))
        _require(order == orders.setdefault(p, order), "unmatched process order")
        for (n, b), panel in panels.items():
            for m in MODES:
                rows = panel.get((p, c, m), {})
                _require(
                    len(rows) == SIZES[n]
                    and rows.keys() == starts.setdefault(n, rows.keys()),
                    "missing or unmatched starts",
                )
    return {
        key: {k: [v[s] for s in sorted(v)] for k, v in panel.items()}
        for key, panel in panels.items()
    }


def _p95(values):
    return sorted(values)[(95 * len(values) - 1) // 100]


def _timing(rows, b):
    count = len(rows)
    times = [r["ns"] for r in rows]
    total = sum(times)
    root = sum(r["root_ns"] for r in rows)
    prepare = sum(r["prepare_ns"] for r in rows)
    return {
        "requests": count,
        "total_ns": total,
        "mean_ns": Fraction(total, count),
        "median_ns": median(map(Fraction, times)),
        "p95_ns": _p95(times),
        "root_mean_ns": Fraction(root, count),
        "prepare_mean_ns": Fraction(prepare, count),
        "remainder_wave_ns": Fraction(total - root - prepare, count * b),
        "host_tail_ns": sum(r["host_tail_ns"] for r in rows),
    }


def _effect(panel, b, pairs):
    costs = {
        (c, m): _timing([r for p in pairs for r in panel[p, c, m]], b)
        for c, m in product((1, 2), MODES)
    }
    q, c = "queue", "capture"
    q1, q2 = (costs[i, q]["remainder_wave_ns"] for i in (1, 2))
    c1, c2 = (costs[i, c]["remainder_wave_ns"] for i in (1, 2))
    d1, d2 = q1 - c1, q2 - c2
    ratios = {
        f"{m}_ratio": costs[2, m]["mean_ns"] / costs[1, m]["mean_ns"] for m in MODES
    }
    controls = {
        f"{mode}_{stage}_change_ns": costs[2, mode][f"{stage}_mean_ns"]
        - costs[1, mode][f"{stage}_mean_ns"]
        for mode, stage in product((q, c), ("root", "prepare"))
    }
    faster = ratios["queue_ratio"] < 1 and q2 < q1
    return {
        **ratios,
        **controls,
        "queue_1_wave_ns": q1,
        "queue_2_wave_ns": q2,
        "capture_1_wave_ns": c1,
        "capture_2_wave_ns": c2,
        "d1_ns": d1,
        "d2_ns": d2,
        "queue_wave_ratio": q2 / q1,
        "capture_wave_ratio": c2 / c1,
        "relative_wave_ratio": (q2 / q1) / (c2 / c1),
        "same_direction": faster and d2 < d1,
        "narrowed": faster and d1 > 0 and 2 * d2 <= d1 and 2 * (q1 - q2) >= d1,
    }


def _mechanism(panel, key, out):
    b = key["budget"]
    changes = []
    for p in PAIRS:
        row = _effect(panel, b, [p])
        changes.append(row)
        out["pairs"].append(
            {**key, "pair": p, "single": PLACEMENT[p], "first": FIRST[p], **row}
        )
    aligned = True
    for label, levels in (
        ("single", PLACEMENT),
        ("first", FIRST),
        ("round", "11112222"),
    ):
        for level in sorted(set(levels)):
            members = [p for p in PAIRS if levels[p] == level]
            row = _effect(panel, b, members)
            if label != "round":
                aligned &= row["same_direction"]
            out["strata"].append({**key, "split": label, "level": level, **row})
    pooled = _effect(panel, b, PAIRS)
    wins = {f"{m}_faster": sum(x[f"{m}_ratio"] < 1 for x in changes) for m in MODES}
    gains = {
        m: wins[f"{m}_faster"] >= 7
        and pooled[f"{m}_ratio"] <= LIMIT
        and median(x[f"{m}_ratio"] for x in changes) <= LIMIT
        for m in MODES
    }
    votes = sum(x["narrowed"] for x in changes)
    saved = pooled["queue_1_wave_ns"] - pooled["queue_2_wave_ns"]
    sufficient = 2 * saved >= pooled["d1_ns"]
    central = {
        f"median_{k}": median(x[k] for x in changes)
        for k in (
            "queue_ratio",
            "queue_wave_ratio",
            "capture_wave_ratio",
            "relative_wave_ratio",
        )
    }
    passed = (
        votes >= 7
        and max(pooled["capture_wave_ratio"], central["median_capture_wave_ratio"])
        <= Fraction(21, 20)
        and max(
            central["median_queue_ratio"],
            central["median_queue_wave_ratio"],
            central["median_relative_wave_ratio"],
        )
        <= LIMIT
        and aligned
        and pooled["narrowed"]
        and sufficient
        and gains["queue"]
        and pooled["queue_wave_ratio"] <= LIMIT
        and pooled["relative_wave_ratio"] <= LIMIT
    )
    broad = gains["queue"] and sum(gains.values()) >= 3
    if passed:
        label = "disproportionate" if broad else "specific"
    elif broad:
        label = "broad"
    elif gains["queue"]:
        label = "both_gain" if gains["capture"] else "queue_gain"
    else:
        label = "unclear"
    out["mechanism"].append(
        {
            **key,
            **pooled,
            **wins,
            **central,
            "pairs_narrowed": votes,
            "aligned": aligned,
            "fixed_capture_ok": sufficient,
            "broad": broad,
            "pattern": label,
            "passed": passed,
        }
    )


def _speed(n, left, right):
    totals, ratios, matched = [], [], []
    for a, b in zip(left, right, strict=True):
        pair = [Fraction(x, y) for x, y in zip(a, b, strict=True)]
        totals.append(Fraction(sum(a), sum(b)))
        ratios.append(median(pair) if n == 1 else totals[-1])
        matched.extend(pair)
    x = [t for block in left for t in block]
    y = [t for block in right for t in block]
    total = Fraction(sum(x), sum(y))
    p95 = Fraction(_p95(x), _p95(y))
    return {
        "min_ratio": min(ratios),
        "median_ratio": median(ratios),
        "max_ratio": max(ratios),
        "min_total_ratio": min(totals),
        "median_total_ratio": median(totals),
        "max_total_ratio": max(totals),
        "total_ratio": total,
        "p95_ratio": p95,
        "paired_ratio_p95": _p95(matched),
        "speed": max(median(ratios), median(totals), total) <= LIMIT
        and max(ratios + totals) < 1
        and p95 <= Fraction(21, 20),
    }


def _gates(panel, key, out):
    for cores, (left, right) in product((1, 2), COMPARISONS):

        def blocks(mode, lower=False, cores=cores):
            return [
                [
                    r["ns"] - (r["host_tail_ns"] if lower else 0)
                    for r in panel[p, cores, mode]
                ]
                for p in PAIRS
            ]

        candidate = blocks(left)
        metrics = _speed(key["n"], candidate, blocks(right))
        lower = (
            _speed(key["n"], candidate, blocks("host", True)) if right == "host" else {}
        )
        out["gates"].append(
            {
                **key,
                "cores": cores,
                "left": left,
                "right": right,
                **metrics,
                **{f"host_lower_{k}": lower.get(k) for k in metrics},
                "passed": metrics["speed"] and lower.get("speed", True),
            }
        )


def tables(processes):
    """Return deterministic rows suitable for the resident TSV writer."""
    out = {k: [] for k in ("timing", "pairs", "strata", "mechanism", "gates")}
    for (n, b), panel in _index(processes).items():
        key = {"n": n, "budget": b}
        for c, m in product((1, 2), MODES):
            rows = [r for p in PAIRS for r in panel[p, c, m]]
            out["timing"].append({**key, "cores": c, "mode": m, **_timing(rows, b)})
        _mechanism(panel, key, out)
        _gates(panel, key, out)
    for name, fields in (
        ("mechanism", ("n",)),
        ("gates", ("n", "cores", "left", "right")),
    ):
        group = itemgetter(*fields)

        failed = {group(row) for row in out[name] if not row["passed"]}
        for row in out[name]:
            row["both_budgets"] = group(row) not in failed
    return out
