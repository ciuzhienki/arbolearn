# usage: python3 -BS screen.py
"""Print the finite terminal decision calculations. No sampled records."""

import sys

from moments import fitted, triples
from visibility import (
    LINEAR,
    PAIR,
    POINTS,
    ambiguity,
    known,
    overlap,
    population,
    remaining,
)

TRANSFER = (("Strong", "Middle"), ("Middle", "Strong"), ("Strong", "Moderate"))


def show(values):
    return [f"{float(x):.10f}" for x in values]


def lower(x):
    k = (x * 10**10).numerator // (x * 10**10).denominator
    return f"{k // 10**10}.{k % 10**10:010d}"


def report():
    yield "point", "pair", "linear", "last", "zero", "one_bit"
    for point, (rho, r) in POINTS.items():
        yield point, *show(known(population(5, rho, r**2)))

    yield (
        "point",
        "other",
        "H_uses_other",
        "other_uses_H",
        "ambiguity",
        "variation_4",
        "floor_48",
        "floor_192",
    )
    for point, (rho, r) in POINTS.items():
        for label, other in (("Pair", PAIR), ("Linear", LINEAR)):
            left, right, both = ambiguity(5, rho, r**2, other)
            tv, affinity = overlap(rho, r**2, other)
            floors = [lower(remaining(affinity, m) * both) for m in (48, 192)]
            yield point, label, *show((left, right, both, tv)), *floors

    yield "train", "test", "triples", "hidden", "pair", "linear", "last"
    for train, (rho, r) in POINTS.items():
        targets = [train, *(k for j, k in TRANSFER if j == train)]
        for count in (4, 16, 64, 256):
            masses = triples(count, rho, r**2)
            for test in targets:
                persistence, reliability = POINTS[test]
                scores = fitted(masses, persistence, reliability**2)
                yield train, test, count, *show(scores)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python3 -BS screen.py")
    for record in report():
        print(*record, sep="\t")
