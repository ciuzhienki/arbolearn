"""Certify the one-pair envelope and a failure of the length-weighted alternative."""

import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from one import prepare
from one_check import check, distribution, l2, normalized
from set_limits import log_range

LEFT = F(22337926351782, 10**14)
RIGHT = LEFT + F(1, 10**14)


def stationary(t):
    a, b = log_range(t)
    return tuple((3 * t + 1) * x - (t + 3) * (t - 1) for x in (a, b))


def envelope(a, b):
    """An upper bound for d/H on [a,b] inside (0,1)."""
    check(0 < a <= b < 1, "interval")
    h = 1 - b + b * log_range(b)[0]
    check(h > 0, "log bound")
    return (1 - a) ** 2 / ((1 + a) * h)


def factor(s):
    return (2 - s) * (1 + s) / 2


def certify():
    check(stationary(LEFT)[1] < 0 < stationary(RIGHT)[0], "stationary point")
    peak = envelope(LEFT, RIGHT)
    check(peak < F(111591233, 10**8), "ratio bound")
    upper = F(125517, 10**5)
    stack = [(F(47, 100), F(1, 2))]
    check(factor(stack[0][0]) * peak < upper, "left tail")
    splits = 0
    while stack:
        a, b = stack.pop()
        bound = peak if a * a < RIGHT else envelope(a * a, a * a)
        if factor(b) * bound >= upper:
            mid = (a + b) / 2
            stack.extend(((a, mid), (mid, b)))
            splits += 1
            check(splits < 1000, "excessive subdivision")
    return peak, splits


def example():
    """Finite two-action witness, evaluated by direct absorption."""
    s = F(48472, 10**5)
    eps = F(1, 10**8)
    p, m, x = (eps, 1 - eps), (F(1), s), (s, F(1))
    u, q = prepare(p, s, m)
    pi = normalized(p, x)
    risk = F(0)
    for (_, i, j), mass in distribution(p, s, m, x).items():
        y = u.copy()
        if i is not None:
            a, b = x[i] * m[j], x[j] * m[i]
            delta = (a - b) / ((a + b) * q)
            y[i] += delta
            y[j] -= delta
        risk += mass * l2(y, pi)
    kl_hi = sum(a * log_range(a / b)[1] for a, b in zip(pi, u, strict=True))
    ratio = (1 - s * s) * risk / (4 * kl_hi)
    check(ratio > F(125516, 10**5), "lower witness")
    return ratio


def length_counterexample():
    s = F(1, 10**6)
    r = (1 - s) ** 2
    series = -log_range(1 - r)[1] / r - 1 - r / 2
    difference = 1 / (2 - s) - s
    lower = 2 * series / ((2 - s) ** 2 * (1 + s) ** 2) - 2 * difference**2
    target = 4 * log_range(F(2))[1] / (1 - s**2)
    check(lower > 5 and target < 3, "length counterexample")
    return lower, target


if __name__ == "__main__":
    bound, count = certify()
    print("d/H upper", float(bound), "splits", count)
    print("relative risk lower", float(example()))
    print("length alternative", *map(float, length_counterexample()))
