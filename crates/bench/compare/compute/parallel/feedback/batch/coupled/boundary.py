"""Exact replays of the closest mixtures found by the finite-contrast screen."""
# usage: python3 -BS boundary.py

from fractions import Fraction as F
from itertools import product

from joint import check, closed
from sparse import l2
from support import phi

# K, indicators of single-label classes, unnormalized student masses, m, x.
EXAMPLES = [
    (2, 0, (1392640, 712704), (885576, 76631), (885577, 76631)),
    (3, 0, (200704, 1458176), (991240, 522864), (991240, 522865)),
    (4, 1, (294912, 1), (971892, 527803), (971847, 527447)),
    (5, 3, (19, 3112960), (569873, 711798), (569642, 711742)),
    (6, 3, (16, 950272), (249976, 676737), (249580, 676700)),
]


def bounds(ratio):
    """Bound the atanh series tail by a geometric sum."""
    x = (ratio - 1) / (ratio + 1)
    check(abs(x) < F(1, 100), "outside local cases")
    center = 2 * sum(x**j / j for j in range(1, 20, 2))
    error = 2 * abs(x) ** 21 / (21 * (1 - x * x))
    return center - error, center + error


def replay(k, fixed, u, m, x):
    # For each non-atomic class split it into arbitrarily many identical labels.
    # Only a simultaneous acceptance can then share a slot.
    prior = tuple(F(w, a) for w, a in zip(u, m, strict=True))
    upper = max(*m, *x)
    probs = closed((prior, k, 1, upper, m, x))
    scale = sum(p * max(i, j) for p, i, j in zip(prior, m, x, strict=True))
    events = {}
    for (i, j), probability in probs.items():
        same = prior[i] * min(m[i], x[i]) / scale if i == j else 0
        if same:
            events[i, j, True] = same
        if same < probability:
            events[i, j, False] = probability - same
    check(sum(events.values()) == 1, "event mass")
    total = visits = 0
    for path in product(events, repeat=k):
        weights = {}
        mass = 1
        for pos, event in enumerate(path):
            i, _, _ = event
            mass *= events[event]
            a = i if (fixed >> i) & 1 else (pos, 0)
            for row, (_, j, shared) in enumerate(path):
                if row == pos or i == j:
                    continue
                b = j if (fixed >> j) & 1 else (row, int(not shared))
                y, z = m[i] * x[j], m[j] * x[i]
                d = F(y - z, y + z) / (k * (k - 1))
                weights[a] = weights.get(a, 0) + d
                weights[b] = weights.get(b, 0) - d
        total += mass * phi(weights.values(), k // 2 + 1)
        visits += mass
    check(visits == 1, "path mass")
    p = [F(v, sum(u)) for v in u]
    q = [a * b for a, b in zip(prior, x, strict=True)]
    pi = [v / sum(q) for v in q]
    cost = total - l2([p[i] - pi[i] for i in range(len(u)) if (fixed >> i) & 1])
    lo = hi = 0
    for a, b in zip(p, pi, strict=True):
        lower, upper = bounds(b / a)
        lo += b * lower
        hi += b * upper
    check(0 < lo <= hi, "logarithm")
    return k * cost / (4 * hi), k * cost / (4 * lo)


if __name__ == "__main__":
    for example in EXAMPLES:
        lower, upper = replay(*example)
        check(0 < lower <= upper < 1, example)
        # Print integer bounds so decimal output also encloses the ratio.
        print(example[0], int(lower * 10**15), int(upper * 10**15) + 1)
