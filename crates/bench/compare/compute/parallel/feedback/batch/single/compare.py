"""Compare independent Rust outputs to rational rounding on every paid record."""
# usage: python3 -BS compare.py INPUT OUTPUT [OTHER]

import argparse
import math
import struct
from pathlib import Path


def check(valid, message):
    if not valid:
        raise ValueError(message)


def rows(source, result):
    while header := source.read(48):
        lo, hi, n, tag = struct.unpack("<QQQQ", header[16:])
        check(n > 0 and tag <= 2, "invalid header")
        data = list(struct.iter_unpack("<QQQdd", source.read(n * 40)))
        values = list(struct.iter_unpack("<dd", result.read(n * 16)))
        check(len(values) == len(data) == n, "missing answers")
        check(
            all(math.isfinite(x) for pair in values for x in pair), "nonfinite result"
        )
        yield tag, lo, hi, data, values
    check(not result.read(1), "extra answers")


def review(source, result, other=None):
    special = {}
    coordinates = 0
    largest = {}
    totals = [0] * 3
    worst = {}
    counts = {}

    def record(key, error, row, *, index=None, threshold=None):
        if threshold is not None and error > threshold:
            counts[key] = counts.get(key, 0) + 1
        if key not in largest or largest[key] < error:
            largest[key] = error
            worst[key] = (row, index)

    with source.open("rb") as reader, result.open("rb") as answers:
        for row, (tag, lo, hi, data, values) in enumerate(rows(reader, answers)):
            n = len(data)
            totals[tag] += 1
            coordinates += n
            _, m, x, *_ = data[0]
            equal = all(m * t == x * s for _, s, t, *_ in data)
            for j, model in enumerate(("pairs", "ordered")):
                actual = [z[j] for z in values]
                expected = [r[j + 3] for r in data]
                if equal:
                    check(not any(actual) and not any(expected), "proportional scores")
                record((model, "drift"), abs(math.fsum(actual)), row, threshold=1e-12)
                errors = [abs(a - b) for a, b in zip(actual, expected, strict=True)]
                k = errors.index(max(errors))
                record((model, "absolute"), errors[k], row, index=k, threshold=1e-12)
                if tag == 1:
                    k = max(range(n), key=lambda k: abs(expected[k]))
                    check(expected[k] != 0, "expected nonzero near tie")
                    record(
                        (model, "near"),
                        errors[k] / abs(expected[k]),
                        row,
                        index=k,
                        threshold=1e-10,
                    )
                for k in range(n):
                    if (expected[k] == 0.0) != (actual[k] == 0.0):
                        kind = "lost" if actual[k] == 0.0 else "residual"
                        key = (model, kind)
                        special[key] = special.get(key, 0) + 1
                    if expected[k]:
                        record(
                            (model, "relative"),
                            errors[k] / abs(expected[k]),
                            row,
                            index=k,
                        )
                        record(
                            (model, "disappeared"),
                            float(actual[k] == 0.0),
                            row,
                            index=k,
                        )
                    elif actual[k]:
                        record((model, "false_positive"), errors[k], row, index=k)
    print("records", *totals, "coordinates", coordinates)
    print("changed zeros", sorted(special.items()))
    for key in sorted(largest):
        print(*key, largest[key], "at", *worst[key], "violations", counts.get(key, 0))
    if other:
        check(other.read_bytes() == result.read_bytes(), "different serialized values")
    check(all(totals), "incomplete strata")
    check(not counts, "accuracy check failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("result", type=Path)
    cli.add_argument("other", nargs="?", type=Path)
    args = cli.parse_args()
    review(args.source, args.result, args.other)
