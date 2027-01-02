"""Ordered corrections, evaluated directly and by linear actions on sparse records."""

from fractions import Fraction as F

from scan import role, sums


def interval(x):
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    bound = F(2) ** exponent
    return bound if bound <= x else bound / 2


def kernel(first, second, *, correct=True):
    """Use the cubic residual directly. Average both directions in the same interval."""
    i, j = interval(first), interval(second)
    h = min(i, j)
    a, b = first / h, second / h
    residual = 0
    if i <= j:
        residual += ((3 - 2 * a) / (3 + 2 * b)) ** 3
    if j <= i:
        residual += ((3 - 2 * b) / (3 + 2 * a)) ** 3
    if i == j:
        residual /= 2
    base = (b - a) / (b + a) * (1 - residual)
    return base + (b - a) / (2 * b) * residual if correct else base


def column(groups, f, values):
    """Apply N of one role."""
    result = [0]
    known = sum(f.a[i] * values[i] for i in groups[0])
    for l, block in enumerate(groups[1:], 1):
        result.append(f.alpha[l] * known + sum(f.b[i] * values[i] for i in block))
        known += sum(f.a[i] * values[i] for i in block)
    return result


def transpose(groups, f, values):
    """Apply the transpose of N."""
    result = {}
    suffix = 0
    for l in reversed(range(len(groups))):
        for i in groups[l]:
            result[i] = f.a[i] * suffix + f.b[i] * values[l]
        suffix += f.alpha[l] * values[l]
    return result


def weights(total, counts, lo, hi, record, m, x):
    """Return the linear action of W or its transpose, with a padded diagonal."""
    ends, blocks = record
    k = len(ends)
    groups = (tuple(dict.fromkeys(ends)), *blocks)
    first, _ = role(total, counts, lo, hi, groups, m)
    second, _ = role(total, counts, lo, hi, groups, x)
    cross = sums(groups, first, second) * F(k, k - 1)
    sums(groups, second, first)
    p = {i: F(0) for i in counts}
    for i in ends:
        p[i] += F(1, k)

    def apply(values, *, reverse=False):
        f, g = (second, first) if reverse else (first, second)
        col = column(groups, g, values)
        total = sum(col)
        out = transpose(groups, f, [total - a for a in col])
        t = sum(p[i] * values[i] for i in counts)
        a = sum(g.mix[i] * values[i] for i in counts) + t * cross
        return {i: out[i] + f.mix[i] * t + p[i] * a for i in counts}

    return apply


def separated(ratios, k, apply):
    """No loop over pairs. Intervals use the actual paid entries only."""
    answer = {i: F(0) for i in ratios}

    def term(row, col):
        left = apply(col)
        right = apply(row, reverse=True)
        for i in ratios:
            answer[i] += row[i] * left[i] - col[i] * right[i]

    buckets = {i: interval(x) for i, x in ratios.items()}
    for h in sorted(set(buckets.values())):
        r = {i: x / h for i, x in ratios.items()}
        short = {i: F(buckets[i] == h) for i in r}
        long = {i: F(1, 2) if buckets[i] == h else F(buckets[i] > h) for i in r}
        for power in range(4):
            u = {i: short[i] * (F(3, 2) - r[i]) ** power for i in r}
            v = {i: long[i] / (F(3, 2) + r[i]) ** min(3, power + 1) for i in r}
            for row, col in ((u, v), (v, u)):
                if power == 3:
                    col = {i: col[i] / (2 * r[i]) for i in r}
                term(row, {i: r[i] * col[i] for i in r})
                term({i: -r[i] * row[i] for i in r}, col)
    return {i: v / (k * (k - 1)) for i, v in answer.items()}
