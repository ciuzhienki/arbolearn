"""Independent sign intervals from exact products of raw blocked T4 timings."""

import json
import re
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb, prod
from pathlib import Path

SEEDS = 12
TASKS = 3
ORDERS = 2
BLOCKS = 41
FAMILY = 2 * 3
ALPHA = Fraction(1, 20)
PEERS = {"jax": "jax", "stock": "reference"}
# One-based nearest ranks.
ENDPOINTS = {
    "median": -(-BLOCKS * 50 // 100),
    "p95": -(-BLOCKS * 95 // 100),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_constant(token):
    raise ValueError(f"invalid JSON constant {token}")


def child_dict(parent, key, where):
    require(key in parent, f"{where}: missing {key!r}")
    value = parent[key]
    require(isinstance(value, dict), f"{where}.{key}: expected object")
    return value


def blocks(train, side, where):
    entry = child_dict(train, side, where)
    where = f"{where}.{side}"
    require("blocks_ns" in entry, f"{where}: missing 'blocks_ns'")
    arrays = entry["blocks_ns"]
    require(
        isinstance(arrays, list) and len(arrays) == ORDERS,
        f"{where}.blocks_ns: expected {ORDERS} arrays",
    )
    for order, array in enumerate(arrays):
        require(
            isinstance(array, list) and len(array) == BLOCKS,
            f"{where}.blocks_ns[{order}]: expected length {BLOCKS}",
        )
        require(
            all(type(x) is int and x > 0 for x in array),
            f"{where}.blocks_ns[{order}]: expected positive integers",
        )
    return arrays


def load_file(path, panel):
    require(path.is_file(), f"missing file {path.name}")
    with path.open("r", encoding="utf-8") as handle:
        document = json.load(
            handle,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    require(isinstance(document, dict), f"{path.name}: top level expected object")
    results = child_dict(document, "results", path.name)
    require(len(results) == TASKS, f"{path.name}: results expected {TASKS} tasks")

    peer = PEERS[panel]
    wrong_peers = set(PEERS.values()) - {peer}
    data = {}
    for task in sorted(results):
        where = f"{path.name}.results[{task!r}]"
        row = child_dict(results, task, f"{path.name}.results")
        train = child_dict(row, "train", where)
        require(
            not wrong_peers.intersection(train),
            f"{where}.train: wrong comparison worker",
        )
        spec = row["spec"]
        require(task == f"{spec['task']}-double-{spec['seed']}", where)
        require(spec["task"] not in data, where)
        data[spec["task"]] = (
            blocks(train, "rust", f"{where}.train"),
            blocks(train, peer, f"{where}.train"),
        )
    return data


def load_all(directory):
    require(directory.is_dir(), "expected directory")
    expected = {f"{s:02d}-{p}.json" for s in range(SEEDS) for p in PEERS}
    found = {
        path.name
        for path in directory.iterdir()
        if re.fullmatch(r"\d+-(jax|stock)\.json", path.name)
    }
    require(
        found == expected,
        f"missing={sorted(expected - found)}, unexpected={sorted(found - expected)}",
    )

    loaded = {}
    task_names = None
    for panel in PEERS:
        loaded[panel] = []
        for seed in range(SEEDS):
            name = f"{seed:02d}-{panel}.json"
            data = load_file(directory / name, panel)
            if task_names is None:
                task_names = set(data)
            require(set(data) == task_names, f"{name}: inconsistent tasks")
            # Reject an exact duplicate of all the timings of a seed.
            require(
                data not in loaded[panel],
                f"{name}: duplicated across seeds",
            )
            loaded[panel].append(data)
    return loaded, sorted(task_names)


def quantile(array, rank):
    return sorted(array)[rank - 1]


def seed_product(data, rank):
    ratios = [
        Fraction(quantile(rust[i], rank), quantile(peer[i], rank))
        for rust, peer in data.values()
        for i in range(ORDERS)
    ]
    require(len(ratios) == TASKS * ORDERS, "missing ratio")
    # Multiply as fractions before sorting.
    return prod(ratios, start=Fraction(1))


def sixth_root(value):
    # Sort exact products before taking the sixth root.
    with localcontext() as context:
        context.prec = 60
        quotient = Decimal(value.numerator) / Decimal(value.denominator)
        return (quotient.ln() / (TASKS * ORDERS)).exp()


def sign_interval_rank():
    chosen = None
    for rank in range(1, SEEDS // 2 + 1):
        tail = Fraction(sum(comb(SEEDS, k) for k in range(rank)), 2**SEEDS)
        bound = FAMILY * 2 * tail
        if bound <= ALPHA:
            # Increasing ranks narrow the interval.
            chosen = (rank, 2 * tail, bound)
    require(chosen is not None, "no interval at this coverage")
    return chosen


def analyze(directory):
    loaded, tasks = load_all(directory)
    lower_rank, single_error, family_error = sign_interval_rank()
    upper_rank = SEEDS + 1 - lower_rank

    panels = {}
    for panel in PEERS:
        panels[panel] = {}
        for endpoint, rank in ENDPOINTS.items():
            ordered = sorted(seed_product(data, rank) for data in loaded[panel])
            roots = [sixth_root(value) for value in ordered]
            with localcontext() as context:
                context.prec = 60
                point = (roots[SEEDS // 2 - 1] + roots[SEEDS // 2]) / 2
            panels[panel][endpoint] = {
                "point": format(point, ".17g"),
                "lower": format(roots[lower_rank - 1], ".17g"),
                "upper": format(roots[upper_rank - 1], ".17g"),
            }

    return {
        "ratio": "rust / peer",
        "tasks": tasks,
        "seeds": SEEDS,
        "interval": {
            "order_statistic_ranks": [lower_rank, upper_rank],
            "per_interval_error_bound": str(single_error),
            "family_size": FAMILY,
            "family_error_bound": str(family_error),
            "family_error_bound_decimal": float(family_error),
            "family_coverage_at_least": float(1 - family_error),
        },
        "panels": panels,
    }


def main():
    if len(sys.argv) != 2:
        print("usage: python3 -I ranks.py DIRECTORY", file=sys.stderr)
        return 2
    try:
        report = analyze(Path(sys.argv[1]))
    except (OSError, ValueError, RecursionError) as error:
        print(f"invalid file {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
