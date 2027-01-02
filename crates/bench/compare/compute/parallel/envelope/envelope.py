"""Bound which root modes can result from changing penalties on a fixed tree."""

from fractions import Fraction as F
from math import isqrt
from typing import NamedTuple


class Node(NamedTuple):
    """An immutable tree occurrence. A leaf keeps its supplied value."""

    credits: int
    value: object
    edges: tuple = ()


class Edge(NamedTuple):
    """A visited action. Its score is reward plus scale times child value."""

    weight: object
    child: Node
    reward: object = 0
    scale: object = 1


def _prior(weights):
    p = tuple(map(F, weights))
    if not p or min(p) <= 0:
        raise ValueError("require positive weights on the visited support")
    total = sum(p)
    return tuple(w / total for w in p)


def _intervals(bounds):
    boxes = tuple((F(lo), F(hi)) for lo, hi in bounds)
    if any(lo > hi for lo, hi in boxes):
        raise ValueError("inverted interval")
    return boxes


def _attainable(p, boxes, a):
    # At a possible mode, raise that score to its upper endpoint and set s = 1 / probability.
    high = boxes[a][1]
    left, right = F(1), F(len(p))
    for w, (lo, _) in zip(p, boxes, strict=True):
        if w < p[a]:
            left = max(left, (lo - high) / (p[a] - w))
        elif w > p[a]:
            right = min(right, (high - lo) / (w - p[a]))
        elif lo > high:
            return False
    if left > right:
        return False

    # Fix the candidate's mass at 1/s. Each other action must have mass at most 1/s.
    minimum, maximum = 1 / right, 1 / left
    for i, (lo, hi) in enumerate(boxes):
        if i != a:
            minimum += p[i] / (p[a] * right + high - lo)
            maximum += p[i] / max(p[i] * left, p[a] * left + high - hi)
    return minimum <= 1 <= maximum


def modes(weights, bounds):
    """All attainable posterior modes, ties included. Scores are in units of the root penalty."""

    p, boxes = _prior(weights), _intervals(bounds)
    if len(p) != len(boxes):
        raise ValueError("one interval per visited action")
    return tuple(i for i in range(len(p)) if _attainable(p, boxes, i))


# Deterministic outward rounding for square roots and the value solve.
_GRID = 1 << 64


def _sqrt(x):
    target = F(x) * _GRID**2
    n = isqrt(int(target))
    return F(n, _GRID), F(n + (n * n != target), _GRID)


def _positive(n):
    if type(n) is not int or n <= 0:
        raise ValueError("credits must be positive integers")
    return n


def _lower(p, scores, c, draws):
    """Bound the original support-conditioned expected score from below."""

    peak = max(scores)
    if min(scores) == peak:
        return peak
    penalty = c * _sqrt(F(1, draws))[1]
    lo, hi = peak, peak + penalty
    for _ in range(64):
        mid = (lo + hi) / 2
        if penalty * sum(w / (mid - q) for w, q in zip(p, scores, strict=True)) > 1:
            lo = mid
        else:
            hi = mid
    return lo - penalty


def _branches(node, c):
    draws = _positive(node.credits) - 1
    if not node.edges or sum(e.child.credits for e in node.edges) != draws:
        raise ValueError("expanded credits must include one for the node itself")
    p = _prior(edge.weight for edge in node.edges)
    bounds = []
    for edge in node.edges:
        scale = F(edge.scale)
        if abs(scale) > 1:
            raise ValueError("absolute scale exceeds one")
        lo, hi = _values(edge.child, c)
        x, y = F(edge.reward) + scale * lo, F(edge.reward) + scale * hi
        bounds.append((min(x, y), max(x, y)))
    return p, bounds


def _values(node, c):
    credits = _positive(node.credits)
    v = F(node.value)
    if not node.edges:
        return v, v
    p, bounds = _branches(node, c)
    draws = credits - 1
    lo = _lower(p, [l for l, _ in bounds], c, draws)
    hi = max(h for _, h in bounds)
    return (v + draws * lo) / credits, (v + draws * hi) / credits


def score_bounds(root, coefficient):
    """Enclose the visited root scores in units of the unchanged root penalty."""

    c = F(coefficient)
    if c <= 0:
        raise ValueError("require a positive coefficient")
    _, boxes = _branches(root, c)
    scale = _sqrt(root.credits - 1)
    result = []
    for box in boxes:
        products = [q * s / c for q in box for s in scale]
        result.append((min(products), max(products)))
    return tuple(result)


def tree_modes(root, coefficient):
    """Outer bound when each internal penalty below the root may shrink independently."""

    boxes = score_bounds(root, coefficient)
    return modes((edge.weight for edge in root.edges), boxes)


def credit_bounds(counts):
    """Enclose root score changes in units of the original root penalty.

    Supply every positive root count. Require scales in [-1, 0] throughout and a shared positive coefficient for the original penalties.
    """

    counts = tuple(map(_positive, counts))
    if not counts:
        raise ValueError("need at least one visited child")
    total = sum(counts)
    rise, fall = [F(0), F(0)], [F(0), F(0)]
    largest_rise = older_fall = F(0)
    for n in range(2, max(counts) + 1):
        factor = F(n - 1, n)
        upper = fall[n - 1]
        if n > 2:
            local = _sqrt(F(total, n - 1))[1]
            upper = max(upper, local + older_fall)
        rise.append(factor * upper)
        fall.append(factor * largest_rise)
        largest_rise = max(largest_rise, rise[n])
        older_fall = max(older_fall, fall[n - 1])
    # A rise in a child's own value lowers its parent's action score.
    return tuple((-rise[n], fall[n]) for n in counts)
