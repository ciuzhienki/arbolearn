"""Compute sharp oracle floors for convex combinations of observed scores."""

import argparse
import sys
from bisect import bisect_right
from fractions import Fraction as F
from pathlib import Path
from typing import NamedTuple


class Floor(NamedTuple):
    mean: F
    center: F
    biased: F
    unbiased: F
    winners: F


def masses(counts, low, high, k):
    """Return the minimum and maximum score laws from prior counts by score."""
    total = sum(counts.values())

    def inside(a):
        return F(low * a, low * a + high * (total - a)) ** k

    acc = 0
    bottom, top = F(1), F(0)
    rows = []
    for score, count in sorted(counts.items()):
        acc += count
        tail, head = inside(total - acc), inside(acc)
        rows.append((score, bottom - tail, head - top))
        bottom, top = tail, head
    return rows


def moments(rows, split):
    """Sum exact moments on intervals entirely to one side of a gap.

    A balanced reduction avoids repeatedly adding one small fraction to a
    denominator with many thousands of digits.
    """
    terms = []
    for i, (v, lo, hi) in enumerate(rows):
        w = hi if i < split else lo
        terms.append((w, v * w, v * v * w))
    while len(terms) > 1:
        pairs = [
            (a + x, b + y, c + z)
            for (a, b, c), (x, y, z) in zip(terms[::2], terms[1::2], strict=False)
        ]
        if len(terms) % 2:
            pairs.append(terms[-1])
        terms = pairs
    mass, first, second = terms[0]
    return 1 - mass, first, second


def solve(prior, scores, factors, low, high, k):
    """Use integer scores and return risks in the square of that unit."""
    if not (0 < low < high and k > 0 and prior):
        raise ValueError("positive prior, stop probability and list count required")
    counts = {}
    z = first = second = 0
    for p, x, m in zip(prior, scores, factors, strict=True):
        if p <= 0 or not low <= m <= high:
            raise ValueError("invalid prior or multiplier")
        counts[x] = counts.get(x, 0) + p
        z += p * m
        first += p * m * x
        second += p * m * x * x
    v = F(first, z)
    winners = (F(second, z) - v**2) / k
    if len(counts) == 1:
        return Floor(v, v, F(0), F(0), winners)
    rows = masses(counts, low, high, k)
    q = [x for x, _, _ in rows]
    initial = bisect_right(q, v)
    at_v = moments(rows, initial)
    gap, a, b = at_v
    biased = b - 2 * v * a + (1 - gap) * v**2
    left, right, j = 1, len(rows) - 1, initial
    while left <= right:
        prob, x, y = at_v if j == initial else moments(rows, j)
        if prob <= 0:
            raise ArithmeticError("two scores cannot occur together")
        center = (v - x) / prob
        if center < q[j - 1]:
            right = j - 1
        elif center > q[j]:
            left = j + 1
        else:
            unbiased = y + prob * center**2 - v**2
            if not 0 <= biased <= unbiased <= winners:
                raise ArithmeticError("impossible oracle comparison")
            return Floor(v, center, biased, unbiased, winners)
        j = (left + right) // 2
    raise ArithmeticError("missing projection")


def endpoints(values, scale):
    base = 10**18
    down = sum((x * base) // scale for x in values)
    up = sum(-((-x * base) // scale) for x in values)
    return down // len(values), -(-up // len(values))


def study(folder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from records import HIGH, LOW, read, reveal

    # isort: split
    from plans import K
    from positions import Q, factor

    keys = reveal()
    titles = ("biased", "unbiased", "winners")
    fields = [t + "_" + side for t in titles for side in ("down", "up")]
    result = ["\t".join(["panel", "phase", "roots", *fields])]
    for name, groups in (("a", ("a0", "a1")), ("b", ("b0", "b1"))):
        rows = []
        for group in groups:
            for r in read(folder, group, keys[group])[0]:
                m = [factor(x, 1) for x in r.scores]
                rows.append((r.phase, solve(r.prior, r.scores, m, LOW, HIGH, K)))
        for phase, title in enumerate(("early", "middle", "late", "all")):
            items = [v for h, v in rows if h == phase or title == "all"]
            if len(items) != (96 if title == "all" else 32):
                raise ValueError("unpaired panel")
            cells = [name, title, str(len(items))]
            for field in titles:
                bounds = endpoints([getattr(v, field) for v in items], Q * Q)
                cells.extend(map(str, bounds))
            result.append("\t".join(cells))
    return "\n".join(result) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    body = study(args.records)
    if args.check and body != Path(__file__).with_suffix(".tsv").read_text():
        raise ValueError("different oracle limits")
    print(body, end="")
