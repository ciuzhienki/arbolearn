"""Verify the two streams and aggregate paired error and timing by game or block."""
# usage: python3 -BS metrics.py LEGACY RECORDS

import argparse
import json
import math
import statistics
import struct
from collections import defaultdict
from pathlib import Path

from work import BOUNDS, METHODS, REPEATS, ROOTS, TIMES, inputs, read, require

NAMES = ("raw", "conditional", "realized")
GAMES = ROOTS // 3
WIDTH = 3


def compression(raw, thin):
    """Check heavy entries and the two adjacent levels using exact integer masses."""
    live = [i for i, x in enumerate(raw) if x]
    require(all(x or y == 0 for x, y in zip(raw, thin, strict=True)), "new slot")
    if len(live) <= WIDTH:
        require(raw == thin, "spurious compression")
        return 0.0, 0.0
    scaled = [abs(raw[i]).as_integer_ratio() for i in live]
    unit = max(d for _, d in scaled)
    weights = {i: n * (unit // d) for i, (n, d) in zip(live, scaled, strict=True)}
    total = sum(weights.values())
    slots = WIDTH
    for i in sorted(live, key=weights.get, reverse=True):
        if weights[i] * slots < total:
            break
        require(raw[i] == thin[i], "lost heavy entry")
        total -= weights.pop(i)
        slots -= 1
    require(slots > 0, "no light slots")
    denominator = unit * slots
    level = total / denominator
    n, d = level.as_integer_ratio()
    side = n * denominator - total * d
    lower = math.nextafter(level, 0.0) if side > 0 else level
    upper = math.nextafter(level, math.inf) if side < 0 else level
    observed = [abs(thin[i]) for i in weights if thin[i]]
    require(
        len(observed) == slots
        and min(observed) == max(observed)
        and observed[0] in (lower, upper),
        "incorrect light level",
    )
    numerator = sum(w * (total - w * slots) for w in weights.values())
    return numerator / (unit * denominator), slots * (upper - lower) ** 2 / 4


def target(rows, beta):
    denominator = sum(r[0] for r in rows)
    normalizer = sum(r[0] * r[beta] for r in rows)
    u = [r[0] / denominator for r in rows]
    pi = [r[0] * r[beta] / normalizer for r in rows]
    g = [x - y for x, y in zip(u, pi, strict=True)]
    return u, pi, g, math.fsum(x * x for x in g)


def kl(u, pi, derivative):
    shift = math.fsum(p * math.expm1(-x) for p, x in zip(u, derivative, strict=True))
    return math.log1p(shift) + math.fsum(
        p * x for p, x in zip(pi, derivative, strict=True)
    )


def measure(reference, slots, data):
    u, pi, g, missing = reference
    p, q, truth = ([x[i] for i in slots] for x in (u, pi, g))
    missing -= math.fsum(x * x for x in truth)
    if missing < 1e-14:
        selected = set(slots)
        missing = math.fsum(x * x for i, x in enumerate(g) if i not in selected)

    def distance(values):
        return missing + math.fsum(
            (x - y) ** 2 for x, y in zip(values, truth, strict=True)
        )

    for name, (_, _, wide, raw, thin) in data.items():
        extra, bound = compression(raw, thin)
        error = distance(raw)
        yield (
            name,
            (
                error,
                error + extra,
                distance(thin),
                kl(p, q, raw),
                kl(p, q, thin),
                sum(x != 0 for x in raw),
                sum(x != 0 for x in thin),
                wide,
                bound,
            ),
        )


def paired(order, mean):
    require(len(order) == len(mean) == GAMES and min(mean) > 0, "game error")
    ratios = sorted(x / y for x, y in zip(order, mean, strict=True))
    return {
        "median": statistics.median(ratios),
        "interval": [ratios[42], ratios[69]],
        "aggregate": math.fsum(order) / math.fsum(mean),
        "worst": ratios[-1],
        "over_1.10": sum(x > 1.1 for x in ratios),
    }


def by_game(by_position):
    games = [[] for _ in range(GAMES)]
    for i, x in enumerate(by_position):
        games[i // 48 * 16 + i % 16].append(x)
    require(all(len(xs) == 3 for xs in games), "game grouping")
    return list(map(statistics.fmean, games))


def analysis(roots, beta, moments, paid):
    labels = ("Zero", "Dense", *METHODS)
    metrics = (*NAMES, "kl", "thin_kl", "support", "thin_support", "wide", "max_round")
    means = {}
    losses = {}
    for name in labels:
        data = moments[name]
        require(len(data) == ROOTS, "positions")
        means[name] = dict(zip(metrics, map(statistics.fmean, zip(*data, strict=True))))
        means[name]["max_round"] = max(x[-1] for x in data)
        for j, key in enumerate(NAMES):
            total = [x[j] for x in data]
            coordinate = [x / len(r) for x, r in zip(total, roots, strict=True)]
            for field, values in ((key, coordinate), (key + "_sum", total)):
                means[name][field] = statistics.fmean(values)
                losses[name, field] = by_game(values)
    comparisons = {
        field: paired(values, losses["Mean", field])
        for (name, field), values in losses.items()
        if name == "Order"
    }
    require(len(paid) == ROOTS * REPEATS, "request count")
    return {
        "beta": beta,
        "requests": len(paid),
        "dense_slots": sum(map(len, roots)) * REPEATS,
        "paid": sum(paid),
        "paid_median": statistics.median(paid),
        "paid_max": max(paid),
        "means": means,
        "order_over_mean": comparisons,
    }


def errors(legacy, root, roots):
    folder = root / "error"
    moments = {b: defaultdict(list) for b in BOUNDS}
    paid = {b: [] for b in BOUNDS}
    for (r, _, i, b), slots, _, data in read(
        "error", folder, legacy, folder / "records"
    ):
        if r == 0:
            ref = target(roots[i], b)
            u, pi, g, zero = ref
            full = kl(u, pi, g)
            moments[b]["Dense"].append(
                (
                    0,
                    0,
                    0,
                    full,
                    full,
                    sum(x != 0 for x in g),
                    sum(x != 0 for x in g),
                    0,
                    0,
                )
            )
            moments[b]["Zero"].append((zero, zero, zero, 0, 0, 0, 0, 0, 0))
            batch = defaultdict(list)
        paid[b].append(len(slots))
        for name, stats in measure(ref, slots, data):
            batch[name].append(stats)
        if r == REPEATS - 1:
            for name, rows in batch.items():
                require(len(rows) == REPEATS, "replicates")
                means = list(map(statistics.fmean, zip(*rows, strict=True)))
                means[-1] = max(row[-1] for row in rows)
                moments[b][name].append(means)
    return {b: analysis(roots, b, moments[b], paid[b]) for b in BOUNDS}


def costs(legacy, root):
    folder = root / "clock"
    records = (folder / "records", root / "clock-arm/records/data")
    blocks = defaultdict(lambda: [0] * TIMES)
    counts = defaultdict(int)
    paid = defaultdict(int)

    def checked(path):
        return read("clock", folder, legacy, path)

    for x, a in zip(*map(checked, records), strict=True):
        require(x[:2] == a[:2], "mismatched slot lists")
        key, slots = x[:2]
        r, direction, _, beta = key
        for k in METHODS:
            for host in [x, a]:
                compression(*host[-1][k][3:])
            n = 2 * len(slots)
            layout = struct.Struct(f"<Q{n}d")

            def bits(row, k=k, layout=layout):
                _, _, wide, raw, thin = row[-1][k]
                return layout.pack(wide, *raw, *thin)

            require(bits(x) == bits(a), f"cross-CPU mismatch {key}, {k}")
        if direction == 0:
            continue
        counts[beta, r, direction] += 1
        paid[beta] += len(slots)
        for host, record in (("HW4", x), ("HW1", a)):
            plan, gather, _ = record[2]
            blocks[host, beta, "plan"][r] += plan
            blocks[host, beta, "gather"][r] += gather
            for name, (dt, thin, *_) in record[3].items():
                for metric, value in (
                    ("gradient", dt),
                    ("thin", thin),
                    ("full", plan + gather + dt),
                    ("compressed", plan + gather + dt + thin),
                ):
                    blocks[host, beta, name, metric][r] += value
    require(
        len(counts) == TIMES * 2 * len(BOUNDS) and set(counts.values()) == {ROOTS},
        "timing blocks",
    )
    for key, series in blocks.items():
        require(min(series) > 0, key)
    for host in ("HW1", "HW4"):
        for beta in BOUNDS:
            relevant = {k[2:]: v for k, v in blocks.items() if k[:2] == (host, beta)}
            medians = {
                "/".join(k): statistics.median(v) / (2 * ROOTS)
                for k, v in relevant.items()
            }
            paired_time = {}
            for field in ("gradient", "full", "compressed"):
                ratios = [
                    x / y
                    for x, y in zip(
                        relevant["Order", field], relevant["Mean", field], strict=True
                    )
                ]
                paired_time[field] = [statistics.median(ratios), sorted(ratios)[-2]]
            yield {
                "host": host,
                "beta": beta,
                "paid": paid[beta],
                "ns": medians,
                "order_over_mean": paired_time,
            }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("legacy", type=Path)
    cli.add_argument("records", type=Path)
    args = cli.parse_args()
    result = {"times": list(costs(args.legacy, args.records))}
    result["error"] = errors(args.legacy, args.records, inputs(args.legacy))
    print(json.dumps(result, indent=2, allow_nan=False))
