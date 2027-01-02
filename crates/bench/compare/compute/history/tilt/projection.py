"""Rational product checks and a detached target for an existing policy gradient."""

from fractions import Fraction as Q
from math import exp, fsum, isfinite, log


def link(k, r):
    return (1 + (2 * r - 1) / k) ** k


def shift(c, k):
    left, right = (link(k, Q(i, 100) + c) for i in (20, 0))
    other, opposite = (link(k, Q(i, 100) + c) for i in (29, 43))
    return (left - right + other - opposite) / 2


def exp_bounds(x):
    """Rational enclosure for a positive exponential with argument at most two."""
    x = Q(x)
    if not 0 <= x <= 2:
        raise ValueError("outside the test range")
    total = term = Q(1)
    for i in range(1, 25):
        term *= x / i
        total += term
    # Every ratio after term 24 is at most x/25.
    return total, total + term * x / (25 - x)


def logistic_bounds(x):
    low, high = exp_bounds(x)
    return low / (1 + low), high / (1 + high)


def counterexamples():
    for c in (Q(0), Q(55, 100)):
        print("shift", c, "fixed", shift(c, 2), "random", shift(c, 4))
    u, v, w = (exp(Q(i, 100)) for i in (40, 58, 86))
    print("pooled exponential probability", (u + v) / (u + 1 + v + w))
    print(
        "mean of per-state probabilities", (1 / (1 + exp(-2)) + 2 / (1 + exp(0.9))) / 3
    )
    print("probability at mean gap", 1 / (1 + exp(-2 / 30)))


def probabilities(values):
    return bool(values) and min(values) > 0 and abs(fsum(values) - 1) < 1e-12


def label(q, p, tau, floor, returns, action=None):
    """Use one detached on-policy outcome or one outcome per action in [0, 1]."""
    if (
        not probabilities(p)
        or not probabilities(q)
        or len(p) != len(q)
        or not 0 < floor <= min(p)
        or not (isfinite(tau) and tau >= 0)
    ):
        raise ValueError("check reference and policy support")
    if any(not 0 <= r <= 1 for r in returns):
        raise ValueError("reward range")
    log_ratio = [log(x) - log(y) for x, y in zip(q, p, strict=True)]
    divergence = fsum(x * v for x, v in zip(q, log_ratio, strict=True))
    alpha = 1 / (1 - tau * log(floor))
    if action is None:
        baseline = fsum(x * r for x, r in zip(q, returns, strict=True))
        reward = [x * (r - baseline) for x, r in zip(q, returns, strict=True)]
    else:
        if len(returns) != 1 or not 0 <= action < len(q):
            raise ValueError("single action required")
        reward = [returns[0] * ((i == action) - x) for i, x in enumerate(q)]
    out = [
        x + alpha * (r - tau * x * (v - divergence))
        for x, v, r in zip(q, log_ratio, reward, strict=True)
    ]
    if min(out) < 0 or abs(fsum(out) - 1) > 1e-12:
        raise ValueError("loss of numerical precision")
    return out


if __name__ == "__main__":
    counterexamples()
