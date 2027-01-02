"""Supplementary exact rank and counting checks for pending nine-date queries."""

from fractions import Fraction as F

from clocks import RANGES, SPARSE, dates


def rank(stops, weights):
    """Use exact elimination on the part strictly before the cutoff."""
    pivots = {}
    for t in stops:
        row = {
            i: F(w)
            for i, w in zip(dates(t), weights, strict=True)
            if i < stops.start - 1 and w
        }
        while row:
            key = min(row)
            if key not in pivots:
                pivots[key] = {k: v / row[key] for k, v in row.items()}
                break
            factor = row[key]
            for k, amount in pivots[key].items():
                v = row.get(k, 0) - factor * amount
                if v:
                    row[k] = v
                else:
                    row.pop(k, None)
    return len(pivots)


def uniform_columns(stops):
    """Find an odd minor independently by adding rows modulo two."""
    pivots = {}
    for t in stops:
        bits = sum(1 << i for i in dates(t) if i < stops.start - 1)
        while bits:
            key = bits.bit_length() - 1
            if key not in pivots:
                pivots[key] = bits
                break
            bits ^= pivots[key]
    return tuple(sorted(pivots))


def counting(stops, levels):
    dimensions = 227
    rank_bound = len(uniform_columns(stops))
    capacity = 3 * 32 * dimensions + 128
    if levels ** (dimensions * rank_bound) <= 2**capacity:
        raise ValueError("no forced collision")
    return F(1, 9 * (levels - 1))


if __name__ == "__main__":
    for stops, levels in zip(RANGES, (3, 2), strict=True):
        print(stops, {name: rank(stops, weights) for name, weights in SPARSE.items()})
        print(
            "Odd minor",
            len(uniform_columns(stops)),
            "radius floor",
            counting(stops, levels),
        )
