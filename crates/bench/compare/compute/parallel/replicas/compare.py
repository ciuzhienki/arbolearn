"""Enumerate every fixed replication count and compare predetermined schedules."""

import sys
from decimal import Decimal
from itertools import product
from math import fsum

from integral import cell

LAWS = ("Slope", "Noise")
RATES = (2, 8, 16)
CAPS = (2, 8, 32, 128, 512, 2048)


def divisors(b):
    return [m for m in range(1, b + 1) if b % m == 0]


def grid(verify=False):
    return {
        (law, rate, b, m): cell(law, rate, b, m, verify=verify)
        for law, rate, b in product(LAWS, RATES, CAPS)
        for m in divisors(b)
    }


def optimum(scores):
    best = min(scores.values())
    return min(k for k, v in scores.items() if v <= best + 1e-10)


def comparisons(data):
    shared = {}
    for b in CAPS:
        shared[b] = optimum(
            {
                m: fsum(
                    data[law, r, b, m]["rmse"] ** 2 for law, r in product(LAWS, RATES)
                )
                / 6
                for m in divisors(b)
            }
        )
    for law, rate, b in product(LAWS, RATES, CAPS):
        local = optimum({m: data[law, rate, b, m]["rmse"] for m in divisors(b)})
        k = b.bit_length() - 1
        limits = {
            "Group": 1,
            "Twins": 2,
            "Square": 2 ** (k // 2),
            "Cube": 2 ** ((k + 1) // 3),
            "Shared": shared[b],
            "Local": local,
        }
        methods = {label: data[law, rate, b, m] for label, m in limits.items()}
        yield (law, rate, b), limits, methods


def emit(*row):
    print(
        *(
            f"{x:.12g}" if isinstance(x, float) else "NA" if x is None else str(x)
            for x in row
        ),
        sep="\t",
    )


def choices(data):
    for i, (key, limits, methods) in enumerate(comparisons(data)):
        row = {}
        for rule in ("Group", "Twins", "Square", "Cube", "Shared", "Local"):
            if rule not in ("Group", "Twins"):
                row[rule + "_m"] = limits[rule]
            for item in ("mean", "rmse", "packets"):
                row[rule + "_" + item] = methods[rule][item]
        if not i:
            emit("law", "rate", "B", "target", *row)
        emit(*key, methods["Group"]["target"], *row.values())


def summary(data):
    emit("law", "rate", "method", "versus", "criterion", "wins", "ties", "losses")
    records = list(comparisons(data))
    for law, rate, name, ref, score in product(
        (*LAWS, "Both"),
        (*RATES, "all"),
        ("Square", "Cube"),
        ("Group", "Twins", "Square", "Shared"),
        ("bias", "rmse"),
    ):
        if name == ref or (law == "Both") != (rate == "all"):
            continue
        diff = [
            methods[ref][score] - methods[name][score]
            for (a, t, _), _, methods in records
            if law in (a, "Both") and rate in (t, "all")
        ]
        emit(
            law,
            rate,
            name,
            ref,
            score,
            sum(x > 1e-10 for x in diff),
            sum(abs(x) <= 1e-10 for x in diff),
            sum(x < -1e-10 for x in diff),
        )


def main(args):
    if args not in ([], ["--choices"], ["--summary"], ["--verify"]):
        raise SystemExit("usage: compare.py [--choices | --summary | --verify]")
    data = grid(verify=args == ["--verify"])
    if args == ["--summary"]:
        summary(data)
    elif args in (["--choices"], ["--verify"]):
        choices(data)
    else:
        emit("law", "rate", "B", "m", "n", "miss_upper", *next(iter(data.values())))
        for key, values in data.items():
            _, _, b, m = key
            n = b // m
            emit(*key, n, f"{Decimal(2) ** (-n):.11e}", *values.values())


if __name__ == "__main__":
    main(sys.argv[1:])
