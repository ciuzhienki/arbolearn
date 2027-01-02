"""Exact arithmetic for conditional differences and a separate deadline identity."""

from fractions import Fraction as Q
from itertools import product


def difference(main, branches):
    """The caller supplies matched branch observations, including their charged work."""
    if not branches:
        raise ValueError("at least one branch")
    return Q(main) - sum(map(Q, branches)) / len(branches)


def adjusted(outcome, blocks):
    """Coefficients must be fixed before seeing the corresponding continuation."""
    return Q(outcome) - sum(Q(c) * difference(x, side) for c, x, side in blocks)


def features(row):
    first, second, third, fail = row
    if not all(x in (0, 1) for x in row):
        raise ValueError("binary reports and terminal event required")
    return first - second, second - third, 2 * first - 1, 2 * third - 1, fail


def kernel(left, right):
    """Ordered pair contribution for distinct independent service requests."""
    a, d, z, _, _ = features(left)
    _, _, w, v, failed = features(right)
    return d * (z + v) - 2 * a * failed * w


def contrast(rows):
    """Compute the off-diagonal mean in one pass, without model parameters."""
    n = a_sum = d_sum = z_sum = fz_sum = same = diagonal = 0
    for row in rows:
        a, d, z, v, fail = features(row)
        n += 1
        a_sum += a
        d_sum += d
        z_sum += v
        fz_sum += fail * z
        same += d * z
        diagonal += d * v - 2 * a * fail * z
    if n < 2:
        raise ValueError("at least two independent rows")
    return Q(
        (n - 1) * same + d_sum * z_sum - 2 * a_sum * fz_sum - diagonal, n * (n - 1)
    )


def projections(law):
    """Offline means and variances of the two orthogonal kernel components."""
    if not law or sum(law.values()) != 1 or min(law.values()) < 0:
        raise ValueError("distribution")
    h = {(x, y): Q(kernel(x, y) + kernel(y, x), 2) for x, y in product(law, repeat=2)}
    first = {x: sum(q * h[x, y] for y, q in law.items()) for x in law}
    location = sum(p * first[x] for x, p in law.items())
    v1 = sum(p * (first[x] - location) ** 2 for x, p in law.items())
    v2 = sum(
        p * q * (h[x, y] - first[x] - first[y] + location) ** 2
        for (x, p), (y, q) in product(law.items(), repeat=2)
    )
    return location, v1, v2
