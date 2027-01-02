"""Exact control costs for two scalar transitions and finite proposal cells."""

from bisect import bisect_left
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple

GAINS = F(1, 2), F(2)
WIDTHS = 2, 4, 8, 16, 32
FEEDBACK = F(2, 5)


def grid(m, design="Uniform"):
    """Map midpoint slots and return integer masses for the entire mapped cells."""
    t = tuple(F(j, m) for j in range(1 - m, m, 2))
    if design == "Uniform":
        return t, (1,) * m
    points = tuple(a + (1 - a * a) / 4 for a in t)
    if design == "Warp":
        return points, (1,) * m
    if design != "Mass":
        raise ValueError(design)
    return points, tuple(range(3 * m - 1, m, -2))


def nearest(points, target):
    i = bisect_left(points, target)
    return min(points[max(0, i - 1) : i + 1], key=lambda a: abs(a - target))


def first(b):
    return F(1) / (2 + b * b)


def tail(y, v, b):
    return v * v + (y + b * v) ** 2


def critic(y, b, exact):
    return y * y / (1 + b * b) if exact else y * y


class Split(NamedTuple):
    root_floor: F
    root_excess: F
    joint_floor: F
    joint_excess: F


def regret(x, b, points):
    """Score every root under continuous feedback and under menu feedback."""
    optimum = x * x * first(b)
    root, joint = [], []
    for u in points:
        y = x + u
        v = -FEEDBACK * y
        root.append(u * u + tail(y, v, b) - optimum)
        joint.append(u * u + tail(y, nearest(points, v), b) - optimum)
    a, c = min(root), min(joint)
    return tuple(Split(a, r - a, c, j - c) for r, j in zip(root, joint, strict=True))


def envelope(lines, left=F(-1), right=F(1)):
    """Yield active pieces of a lower envelope. Lines are slope, intercept, label."""
    stack = []
    for slope, intercept, move in sorted(lines, key=lambda line: (-line[0], *line[1:])):
        if stack and slope == stack[-1][0]:
            continue
        while stack:
            old, cost, _, begin = stack[-1]
            switch = (intercept - cost) / (old - slope)
            if switch > begin:
                break
            stack.pop()
        stack.append((slope, intercept, move, switch if stack else left))
    previous = right
    for _, _, move, begin in reversed(stack):
        if begin < previous:
            yield begin, previous, move
            previous = begin


def roots(points, target):
    # Minimize (u + target * x)^2 over u for each possible start.
    return envelope((2 * target * u, u * u, u) for u in points)


def pairs(points, b, lo=F(-1), hi=F(1), fixed=None):
    actions = points if fixed is None else (fixed,)
    # Each cost has the same quadratic term x^2.
    return envelope(
        (
            (2 * (u + b * v), u * u + tail(u, v, b), (u, v))
            for u, v in product(actions, points)
        ),
        lo,
        hi,
    )


def square(lo, hi, a, k):
    """Integrate (a + k*x)^2 over this piece with density 1/2."""
    y, z = a + k * lo, a + k * hi
    return (hi - lo) * (y * y + y * z + z * z) / 6


def integrate(points, b, choice):
    """Continuous and menu execution regret averaged over every x in [-1,1]."""
    target = first(b)
    if choice == "Pair":
        pieces = pairs(points, b)
    else:
        gain = {"Hold": F(1, 2), "Exact": target, "Blind": F(1, 3)}[choice]
        pieces = (
            sub
            for lo, hi, u in roots(points, gain)
            for sub in pairs(points, b, lo, hi, u)
        )
    continuous = residual = length = F(0)
    for lo, hi, (u, v) in pieces:
        length += hi - lo
        continuous += (1 + 1 / (1 + b * b)) * square(lo, hi, u, target)
        residual += (1 + b * b) * square(lo, hi, v + FEEDBACK * u, FEEDBACK)
    if length != 2:
        raise ArithmeticError("incomplete envelope")
    return continuous, continuous + residual


def summary(m, b):
    points, _ = grid(m)
    scores = {
        name: integrate(points, b, name) for name in ("Hold", "Exact", "Blind", "Pair")
    }
    a, c = scores["Exact"][0], scores["Pair"][1]
    return {k: Split(a, r - a, c, j - c) for k, (r, j) in scores.items()}


def probes():
    """Exact costs backed up with one extra second action per root action."""
    x, b = F(1, 8), GAINS[0]
    points, _ = grid(2)
    for successors in product(points, repeat=2):
        scores = tuple(
            u * u + (critic(x + u, b, True) + tail(x + u, v, b)) / 2
            for u, v in zip(points, successors, strict=True)
        )
        yield successors, scores


def weighted_mode(costs, weights, n, c):
    """Index of the two-action posterior mode decided by its derivative at 1/2."""
    a, b = weights
    gap = costs[1] - costs[0]
    bias = F(2) * c * (a - b) / (a + b)
    if gap * bias < 0 and n * gap * gap == bias * bias:
        return 0
    larger = gap if n * gap * gap >= bias * bias else bias
    return int(larger < 0)
