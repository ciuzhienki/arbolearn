"""Two-state range tests. Use fractions for exact checks on small problems."""

from typing import NamedTuple


class Limits(NamedTuple):
    low: tuple
    high: tuple
    plain: object
    weighted: object
    signed: object


def followed_by(left, right):
    """Each pair represents intercept and slope. The later time acts first."""
    a, b = left
    c, d = right
    return a + b * c, b * d


def suffix(maps, end):
    """Exclusive scan with an unpaired last entry promoted on odd levels."""
    if not maps:
        return []
    levels = []
    while len(maps) > 1:
        levels.append(maps)
        last = len(maps) - len(maps) % 2
        maps = [followed_by(maps[i], maps[i + 1]) for i in range(0, last, 2)] + maps[
            last:
        ]
    tails = [end]
    for level in reversed(levels):
        current = []
        for i, tail in enumerate(tails):
            if 2 * i + 1 < len(level):
                a, b = level[2 * i + 1]
                current.append(a + b * tail)
            current.append(tail)
        tails = current
    return tails


def shape(pair):
    """Common shift for the second interval and largest row width."""
    first, second = pair
    l0, l1 = min(first), min(second)
    u0, u1 = max(first), max(second)
    if min(l0, l1) < 0 or max(u0, u1) > 1:
        raise ValueError("invalid transition probability")
    return sorted((0, l1 - l0, u1 - u0))[1], max(u0 - l0, u1 - l1)


def control(layers, impulses, endpoint):
    """Minimize or maximize the expected sum of P(state one) times each impulse."""
    a = b = 0
    for pair, r in zip(reversed(layers), reversed(impulses), strict=True):
        z = r + b - a
        a, b = (a + endpoint(p * z for p in row) for row in pair)
    return a, b


def compare(layers, impulses):
    """Use impulses[t] = supplied minus actual next readout difference."""
    coeff = [shape(pair) for pair in layers]
    maps = [(k * r, k) for (k, _), r in zip(coeff, impulses, strict=True)]
    tails = suffix(maps, 0)
    a = plain = weighted = signed = 0
    for (k, w), r, h in zip(coeff, impulses, tails, strict=True):
        a = w + abs(k) * a
        plain += (w + abs(k)) * abs(r)
        weighted += a * abs(r)
        signed += w * abs(r + h)
    return Limits(
        control(layers, impulses, min),
        control(layers, impulses, max),
        plain,
        weighted,
        signed,
    )
