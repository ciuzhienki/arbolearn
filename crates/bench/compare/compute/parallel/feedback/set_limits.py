"""Verify candidate counterexamples with rational arithmetic and two-sided log bounds."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

from one_check import check, l2, normalized
from set_check import verify
from set_label import label


def logarithm(value, terms=36):
    """Exact rational bounds from the odd series for 2 atanh(t)."""
    if not 1 <= value <= 2:
        raise ValueError("expected a reduced argument")
    t = (value - 1) / (value + 1)
    low = 2 * sum(t ** (2 * i + 1) / (2 * i + 1) for i in range(terms))
    rest = 2 * t ** (2 * terms + 1) / ((2 * terms + 1) * (1 - t**2))
    return low, low + rest


def log_range(x):
    if x <= 0:
        raise ValueError("nonpositive input")
    if x < 1:
        low, high = log_range(1 / x)
        return -high, -low
    n = 0
    while x > 2:
        x /= 2
        n += 1
    a, b = logarithm(x)
    c, d = logarithm(F(2))
    return a + n * c, b + n * d


def limits(p, s, m, x):
    pi, u = normalized(p, x), normalized(p, m)
    risk = F(0)
    for mask in range(1, 1 << len(p)):
        weight, estimate = label(
            p, s, m, {i: a for i, a in enumerate(x) if mask >> i & 1}
        )
        risk += weight * l2(estimate, pi)
    low = high = F(0)
    for left, right in zip(pi, u, strict=True):
        a, b = log_range(left / right)
        low += left * a
        high += left * b
    check(0 < low <= high, "inconclusive logarithm")
    value = risk * (1 - s * s) / 4
    return value / high, value / low


def audit(record):
    weights = record["p"]
    p = [x / sum(weights) for x in weights]
    s, m, x = record["s"], record["m"], record["x"]
    check(len(p) == len(x) == len(m) == record["n"], "size")
    _, direct = verify(p, s, m, x)
    low, high = limits(p, s, m, x)
    check(high - low < F(1, 10**12), "loose bound")
    check(abs(direct - float(high)) < 1e-12, "disagrees with absorption")
    result = "above" if low > 1 else "below" if high < 1 else "ambiguous"
    print(
        len(p),
        record["local"],
        record["seed"],
        result,
        float(record["best"]),
        float(low),
        float(high),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    opts = cli.parse_args()
    for line in opts.records.read_text().splitlines():
        audit(json.loads(line, parse_float=F))
