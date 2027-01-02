"""Deterministic calculations only. Parameters here are oracle laws for auditing."""

from fractions import Fraction as F
from math import comb


def stopping(t, p, q, x):
    """Check a supplied rational posterior and return the uncapped lazy costs.

    None denotes infinite unconditional mean cost, including runs that never stop.
    These laws belong only in the analytical check, never in the sampler.
    """
    t = F(t)
    inputs = list(zip(map(F, p), map(F, q), map(F, x), strict=True))
    if t <= 0 or any(a <= 0 or not 0 <= b <= 1 or y <= 0 for a, b, y in inputs):
        raise ValueError("expected a positive prior and posterior on the same menu")
    if sum(a for a, _, _ in inputs) != 1 or sum(y for _, _, y in inputs) != 1:
        raise ValueError("unnormalized law")
    scale = t + sum(y * b for _, b, y in inputs)
    if any(t * a != y * (scale - b) for a, b, y in inputs):
        raise ValueError("incorrect posterior")
    if scale < 1:
        return sum(t * a / (1 - b) for a, b, _ in inputs), None, None
    if scale == 1:
        return F(1), None, None
    return F(1), t / (scale - 1), 1 / (scale - 1)


def gate_tail(t, cap):
    """Probability that the tree has more than cap internal nodes before pruning."""
    r = F(1, 1 + t)
    return 1 - sum(
        (comb(2 * m, m) // (m + 1)) * r**m * (1 - r) ** (m + 1) for m in range(cap + 1)
    )


def capped(t, p, q, cap):
    """Exact law of lazy with a finite cap, via disjoint returned masses."""
    r = F(1, 1 + t)
    mass = [tuple((1 - r) * a for a in p)]
    failed = []
    costs = [F(1)]
    for n in range(cap):
        failed.append(sum((1 - h) * v for h, v in zip(q, mass[n], strict=True)))
        # If the first subtree overflows, there is no gate reward or right subtree.
        costs.append(
            1
            - r
            + r
            * (
                costs[n]
                + sum(map(sum, mass))
                + sum(failed[j] * costs[n - j] for j in range(n + 1))
            )
        )
        mass.append(
            tuple(
                r
                * (
                    h * mass[n][i]
                    + sum(failed[j] * mass[n - j][i] for j in range(n + 1))
                )
                for i, h in enumerate(q)
            )
        )
    overflow = 1 - sum(map(sum, mass))
    return (
        tuple(sum(col) + a * overflow for a, col in zip(p, zip(*mass), strict=True)),
        overflow,
        costs[-1],
    )


def binary_step(t, p, delta, x):
    return (t * p + x + delta * x * (1 - x)) / (1 + t)


def bounds(t, p, delta, depth):
    """Exact finite-depth lower/upper laws, and count of live boundary leaves."""
    t, p, delta = map(F, (t, p, delta))
    lo, hi, active, cost = F(0), F(1), F(1), F(0)
    for _ in range(depth):
        cost += active
        active *= ((1 + delta) * (1 - lo) + (1 - delta) * hi) / (1 + t)
        lo = binary_step(t, p, delta, lo)
        hi = binary_step(t, p, delta, hi)
    return lo, hi, active, cost


def cost_interval(t, p, delta, depth=512, bits=128):
    """Enclose infinite work by rounding every step out and bounding the tail."""
    t, p, delta = map(F, (t, p, delta))
    if t <= 0 or not 0 < p < 1 or not -1 <= delta <= 1:
        raise ValueError("require positive penalty and both labels with a valid gap")
    unit = 1 << bits

    def step(x, up):
        return F(-((-x * unit) // 1) if up else (x * unit) // 1, unit)

    def side(up):
        lo, hi, active, spent = F(0), F(1), F(1), F(0)
        for n in range(depth + 1):
            factor = ((1 + delta) * (1 - lo) + (1 - delta) * hi) / (1 + t)
            if n == depth:
                if not up:
                    return spent + active
                if factor >= 1:
                    raise ValueError(
                        "increase the depth or precision for a finite certificate"
                    )
                return spent + active / (1 - factor)
            spent += active
            active = step(active * factor, up)
            lo = step(binary_step(t, p, delta, lo), not up)
            hi = step(binary_step(t, p, delta, hi), up)

    return side(False), side(True)


def plugin(t, p, high, low, n=5):
    """Marginal output bracket for a fixed 3n-call empirical posterior."""

    def weight(j, s):
        return comb(n, j) * s**j * (1 - s) ** (n - j)

    t, p, high, low = map(F, (t, p, high, low))
    # Delta count determines the policy once the prior count is fixed.
    gaps = {}
    for i in range(n + 1):
        for j in range(n + 1):
            gaps[i - j] = gaps.get(i - j, 0) + weight(i, high) * weight(j, low)
    lower = upper = F(0)
    for j in range(n + 1):
        empirical = F(j, n)
        for gap, chance in gaps.items():
            delta = F(gap, n)
            lo, hi = F(0), F(1)
            if j in (0, n):
                lo = hi = empirical
            else:
                for _ in range(64):
                    mid = (lo + hi) / 2
                    if binary_step(t, empirical, delta, mid) > mid:
                        lo = mid
                    else:
                        hi = mid
            lower += weight(j, p) * chance * lo
            upper += weight(j, p) * chance * hi
    return lower, upper


def examples():
    # Solve the first-order condition for p to obtain exact test cases.
    for t, p, delta, x in [
        (2, F(45, 64), F(1, 2), F(3, 4)),
        (1, F(21, 32), F(1, 2), F(3, 4)),
        (F(1, 2), F(9, 16), F(1, 2), F(3, 4)),
        (F(1, 4), F(3, 8), F(1, 2), F(3, 4)),
        (F(1, 10), F(1, 2), F(0), F(1, 2)),
    ]:
        assert t * (x - p) == delta * x * (1 - x)
        lo, hi, _, cost = bounds(t, p, delta, 4)
        low, high = cost_interval(t, p, delta)
        assert high - low < F(1, 10**8)
        print(
            f"t={t} p={p} delta={delta} x={x} E[queries]={float(low):.6f} "
            f"4-layer cost={float(cost):.6f} TV={float(abs(x - (hi + lo) / 2)):.6f} "
            f"bound={float((hi - lo) / 2):.6f}"
        )
        high, low = (1 + delta) / 2, (1 - delta) / 2
        lower, upper = plugin(t, p, high, low)
        assert upper - lower < F(1, 10**16)
        print(f"5+5+5 plug-in TV={float(abs((lower + upper) / 2 - x)):.6f}")
        prob, priors, rewards = stopping(t, (1 - p, p), (low, high), (1 - x, x))
        print(f"uncapped lazy stop={prob} priors={priors} rewards={rewards}")
        y, risk, expected = capped(t, (1 - p, p), (low, high), 7)
        print(
            f"7-gate lazy cost={float(expected):.6f} TV={float(abs(y[1] - x)):.6f} "
            f"overflow={float(risk):.6f} Catalan bound={float(gate_tail(t, 7)):.6f}"
        )


if __name__ == "__main__":
    examples()
