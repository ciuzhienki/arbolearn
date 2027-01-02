"""Whole sessions determine progress. Per-request and prefix summaries show risk."""

from collections import defaultdict
from fractions import Fraction
from statistics import median

import plan as p


def latencies(run):
    ends = run["ends"]
    return [b - a for a, b in zip([0, *ends[:-1]], ends, strict=True)]


def nearest(values, pct):
    return sorted(values)[(pct * len(values) - 1) // 100]


def delays(both):
    first, second = zip(*both, strict=True)
    latency95 = nearest(first, 95)
    baseline95 = nearest(second, 95)
    slower5 = sum(20 * x > 21 * y for x, y in both)
    return {
        "requests": len(first),
        "median_ns": nearest(first, 50),
        "baseline_median_ns": nearest(second, 50),
        "p95_ns": latency95,
        "baseline_p95_ns": baseline95,
        "slower": sum(x > y for x, y in both),
        "slower_5pct": slower5,
        "worst_request_ratio": max(x / y for x, y in both),
        "worst_extra_ns": max(0, max(x - y for x, y in both)),
        "tail_warning": int(
            20 * latency95 > 21 * baseline95 or 10 * slower5 > len(first)
        ),
    }


def phases(case, pairs):
    # Each pair is ordered by its public restart index. Count visits
    # per shape so the two startup requests are visible for both slots.
    data = defaultdict(list)
    for restart, (a, b) in enumerate(pairs):
        uses = defaultdict(int)
        for ids, x, y in zip(
            p.requests(restart, case), latencies(a), latencies(b), strict=True
        ):
            n = len(ids)
            stage = ("first", "second", "later")[min(2, uses[n])]
            uses[n] += 1
            data[n, "all"].append((x, y))
            data[n, stage].append((x, y))
    for (n, stage), both in data.items():
        yield {"rows": n, "use": stage, **delays(both)}


def compare(pairs):
    """Each pair contains one complete candidate and one baseline session."""
    ca = [a["wall"] for a, _ in pairs]
    cb = [b["wall"] for _, b in pairs]
    ratios = [Fraction(x, y) for x, y in zip(ca, cb, strict=True)]
    total, base = sum(ca), sum(cb)
    omitted = max(Fraction(total - x, base - y) for x, y in zip(ca, cb, strict=True))
    first = [v for a, _ in pairs for v in latencies(a)]
    second = [v for _, b in pairs for v in latencies(b)]
    both = list(zip(first, second, strict=True))
    # Open prefixes include all setup so far. Last position can still lose
    # when releasing the cached graphs. Closed times below include release.
    sustained = 1 + max(
        (
            j
            for a, b in pairs
            for j, (x, y) in enumerate(zip(a["ends"], b["ends"], strict=True), 1)
            if x >= y
        ),
        default=0,
    )
    count = len(pairs[0][0]["ends"])
    return {
        "sessions": len(pairs),
        "total_ns": total,
        "baseline_ns": base,
        "ratio": total / base,
        "median_ratio": float(median(ratios)),
        "worst_ratio": float(max(ratios)),
        "worst_omit_one": float(omitted),
        "slower_sessions": sum(x > 1 for x in ratios),
        "sustained_open": sustained if sustained <= count else None,
        "tied_sessions": sum(x == 1 for x in ratios),
        **delays(both),
        "passes": int(
            10 * total <= 9 * base
            and 10 * median(ratios) <= 9
            and max(ratios) < 1
            and 20 * omitted <= 19
        ),
    }


def prefixes(pairs):
    for n in p.PREFIXES:
        if n > len(pairs[0][0]["ends"]):
            break
        times = [(a["ends"][n - 1], b["ends"][n - 1]) for a, b in pairs]
        yield {
            "through": n,
            "ratio": sum(x for x, _ in times) / sum(y for _, y in times),
            "worst": max(x / y for x, y in times),
            "slower": sum(x > y for x, y in times),
        }


def tables(raws, resources, monitor):
    import results

    groups = defaultdict(list)
    blocks = []
    for i, raw in enumerate(raws):
        grids = {s[0]: s[3] + s[4] for s in raw["plans"]}
        for case in raw["cases"]:
            key = raw["math"], case["name"]
            group = {r["route"]: r for r in case["runs"]}
            p.d.check(len(groups[key]) == raw["restart"], "restart order")
            groups[key].append(group)
            sizes = (
                [1, 32] if key[1] == p.ALT else [1 if key[1].startswith("one") else 32]
            )
            for slot, r in enumerate(case["runs"]):
                j = r["route"]
                allocated = [grids[n] for n in sizes]
                extra = 0 if j == 0 else max(allocated) if j == 3 else sum(allocated)
                blocks.append(
                    {
                        "process": i,
                        "math": key[0],
                        "case": key[1],
                        "restart": raw["restart"],
                        "slot": slot,
                        "route": p.ROUTES[j],
                        "calls": len(r["ends"]),
                        "wall_ns": r["wall"],
                        "first_ns": r["ends"][0],
                        "last_return_ns": r["ends"][-1],
                        "close_ns": r["wall"] - r["ends"][-1],
                        "reservations": r["allocations"],
                        "captures": r["captures"],
                        "replays": r["replays"],
                        "extra_device_bytes": extra,
                    }
                )
    comparisons, points, screen, segments = [], [], [], []
    for (mode, name), runs in sorted(groups.items()):
        info = {"math": mode, "case": name}
        labels = [(2, 0), (2, 1), (1, 0)]
        if name == p.ALT:
            labels.extend(((3, 0), (2, 3)))
        evaluated = {}
        for a, b in labels:
            pairs = [(run[a], run[b]) for run in runs]
            header = {**info, "candidate": p.ROUTES[a], "baseline": p.ROUTES[b]}
            row = compare(pairs)
            evaluated[a, b] = row
            comparisons.append({**header, **row})
            if a == 2 and b in (0, 1):
                segments.extend({**header, **x} for x in phases(name, pairs))
                points.extend({**header, **x} for x in prefixes(pairs))
        left, right = evaluated[2, 0], evaluated[2, 1]
        screen.append(
            {
                **info,
                "graph_direct": left["ratio"],
                "graph_eager": right["ratio"],
                "passes": int(left["passes"] and right["passes"]),
                "warning": int(left["tail_warning"] or right["tail_warning"]),
            }
        )
    return {
        name + ".tsv": results.tsv(rows)
        for name, rows in (
            ("blocks", blocks),
            ("pairs", comparisons),
            ("prefixes", points),
            ("phases", segments),
            ("monitor", [monitor]),
            ("screen", screen),
            ("resources", resources),
        )
    }
