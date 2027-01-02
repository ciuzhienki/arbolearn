"""Charge fixed preparation and graph capture separately from repeated predictions."""

import struct
from collections import defaultdict

import design as d


def ratio(rows, a, b):
    return sum(ns[a] for _, _, ns in rows) / sum(ns[b] for _, _, ns in rows)


def quantile(rows, route, percent):
    samples = sorted(ns[route] for _, _, ns in rows)
    return samples[(len(samples) * percent - 1) // 100]


def charge(run, a, b):
    # Compare against an already operational alternative. Dry runs consume time.
    t = run["setup_ns"]
    return (t["reserve"] + t["eager"] if b == 0 else 0) + (
        t["capture"] + t["graph"] if a == 2 else 0
    )


def payback(run, a, b):
    rows = run["trials"]
    saved = sum(ns[b] - ns[a] for _, _, ns in rows)
    if saved <= 0:
        return None
    return (len(rows) * charge(run, a, b) + saved - 1) // saved


def compare(runs, a, b):
    rows = [row for run in runs for row in run["trials"]]
    baseline = sum(ns[b] for _, _, ns in rows)
    candidate = sum(ns[a] for _, _, ns in rows)
    orders = [ratio([r for r in rows if r[1] == j], a, b) for j in range(6)]
    early = {j for j, seq in enumerate(d.ORDERS) if seq.index(a) < seq.index(b)}
    by_order = [
        ratio([r for r in rows if (r[1] in early) == before], a, b)
        for before in (True, False)
    ]
    process = [ratio(run["trials"], a, b) for run in runs]
    p95 = [quantile(rows, side, 95) for side in (a, b)]
    passed = (
        10 * candidate <= 9 * baseline
        and max(process) < 1
        and max(orders) < 1
        and p95[0] <= p95[1]
    )
    breaks = [payback(run, a, b) for run in runs]
    last = max(breaks) if None not in breaks else None
    return {
        "candidate": d.ROUTES[a],
        "baseline": d.ROUTES[b],
        "calls": len(rows),
        "mean_ns": candidate / len(rows),
        "baseline_mean_ns": baseline / len(rows),
        "ratio": candidate / baseline,
        "median_ns": quantile(rows, a, 50),
        "baseline_median_ns": quantile(rows, b, 50),
        "p95_ns": p95[0],
        "baseline_p95_ns": p95[1],
        "slower": sum(ns[a] > ns[b] for _, _, ns in rows),
        "slowest_ratio": max(ns[a] / ns[b] for _, _, ns in rows),
        "worst_process_ratio": max(process),
        "before_ratio": by_order[0],
        "after_ratio": by_order[1],
        **{f"order{i}": v for i, v in enumerate(orders)},
        "worst_break_even": last,
        "passes": int(passed),
    }


def screen(fixed, direct):
    if not (fixed["passes"] and direct["passes"]):
        return "hold"
    cost = max(fixed["worst_break_even"], direct["worst_break_even"])
    if cost <= 32:
        return "by32"
    return "by128" if cost <= 128 else "warm"


def process(raw, stats, samples, error):
    setup, rows = raw["setup_ns"], raw["trials"]
    observed = [s for t, s in samples if stats["start"] <= t <= stats["stop"]]
    measured = sum(sum(ns) for _, _, ns in rows)
    other = stats["wall_ns"] - measured - sum(setup.values())
    d.check(other >= 0, "worker clocks exceed process duration")
    return {
        **{
            v + "_ns": setup[v]
            for v in ("load", "direct", "reserve", "eager", "capture", "graph")
        },
        "fixed_switch_ns": charge(raw, 1, 0),
        "graph_from_fixed_ns": charge(raw, 2, 1),
        "graph_from_direct_ns": charge(raw, 2, 0),
        "timed_ns": measured,
        "other_ns": other,
        "wall_ns": stats["wall_ns"],
        "cpu_ns": stats["cpu_ns"],
        "rss_kib": stats["rss_kib"],
        "samples": len(observed),
        "peak_board_mib": max(observed, default=None),
        "break_even_fixed": payback(raw, 2, 1),
        "break_even_direct": payback(raw, 2, 0),
        "stem": raw["plan"][0],
        "block": raw["plan"][1],
        "workspace": raw["plan"][2],
        "reference_max_abs": error,
        "score_sha256": d.digest(d.canonical(raw["scores"])),
    }


def tsv(rows):
    def cell(value):
        if value is None:
            return "NA"
        return format(value, ".10g") if isinstance(value, float) else str(value)

    fields = list(rows[0])
    lines = ["\t".join(fields)] + [
        "\t".join(cell(row[f]) for f in fields) for row in rows
    ]
    return ("\n".join(lines) + "\n").encode()


def first_root(run):
    words = run["scores"]["0"][:66]
    return struct.unpack("<66f", struct.pack("<66I", *words))


def tables(raws, status, samples, errors):
    stats = status["runs"]
    processes, pairs, decisions = [], [], []
    grouped = defaultdict(list)
    for i, ((r, math, n), raw, run, error) in enumerate(
        zip(d.schedule(), raws, stats, errors, strict=True)
    ):
        grouped[math, n].append(raw)
        processes.append(
            {
                "index": i,
                "restart": r,
                "math": math,
                "rows": n,
                **process(raw, run, samples, error),
            }
        )
    reference = first_root(grouped["fma", 1][0])
    for (math, n), runs in sorted(grouped.items()):
        key = {"math": math, "rows": n, "primary": int(n in (1, 32))}
        fixed = compare(runs, 2, 1)
        direct = compare(runs, 2, 0)
        for item in (compare(runs, 1, 0), fixed, direct):
            pairs.append({**key, **item})
        decisions.append(
            {
                **key,
                "root0_vs_fma1_max_abs": max(
                    abs(a - b)
                    for a, b in zip(reference, first_root(runs[0]), strict=True)
                ),
                "graph_fixed": fixed["ratio"],
                "graph_direct": direct["ratio"],
                "pay_fixed": fixed["worst_break_even"],
                "pay_direct": direct["worst_break_even"],
                "result": screen(fixed, direct),
            }
        )
    resources = {
        "features_ns": status["features_ns"],
        "write_ns": status["write_ns"],
        "workers_ns": sum(r["wall_ns"] for r in stats),
        "worker_cpu_ns": sum(r["cpu_ns"] for r in stats),
        "worker_peak_rss_kib": max(r["rss_kib"] for r in stats),
        "monitor": status["monitor"]["state"],
        "readings": len(status["samples"]),
        "valid": len(samples),
        "malformed": len(status["samples"]) - len(samples),
        "unsampled_workers": sum(p["samples"] == 0 for p in processes),
    }
    return {
        "resources.tsv": tsv([resources]),
        "processes.tsv": tsv(processes),
        "pairs.tsv": tsv(pairs),
        "screen.tsv": tsv(decisions),
    }
