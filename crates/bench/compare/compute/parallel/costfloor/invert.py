"""Certify necessary mean spend for a fixed error ceiling by reversing the supporting line."""

from fractions import Fraction
from math import fsum, hypot, isfinite

import cert


def point(pi, delta, alpha, x):
    """Solve for d in the local minimum of f(d) + x**2 d. Used only to propose a witness."""
    z = x / pi
    t = 1.0
    for _ in range(12):
        u = hypot(t, z)
        d = delta / u
        v = alpha / t
        diff = d + v - 1
        if abs(diff) < 2e-15:
            break
        t = min(1.0, max(alpha, t + t * diff / (v + d * (t / u) ** 2)))
    return delta / hypot(t, z), pi * t


def required(cases, ceiling):
    cases = tuple(cases)
    target = Fraction(ceiling)
    if target < 0:
        raise ValueError("negative loss cap")
    entries, _, n = cert._pool(cases, 1)
    if target >= 1:
        # A trivial bound avoids converting huge error caps to binary64.
        return Fraction()
    if not target:
        # Zero conditional error forces every variance floor to vanish.
        return (
            sum(
                Fraction((w - a) * (total - w), w * (total - w + a))
                for w, a, total in entries
            )
            / n
        )
    groups = {}
    for w, a, total in entries:
        if w != a and w < total:
            key = (w, a, total)
            groups[key] = groups.get(key, 0) + 1
    if not groups:
        return Fraction()
    rows = []
    for (w, a, total), count in groups.items():
        den = w * (total - w + a)
        delta = (w - a) * (total - w) / den
        alpha = a * total / den
        pi = w / total
        if pi and delta and alpha:
            rows.append(((w, a, total), count, pi, delta, alpha))
    if not rows:
        return Fraction()
    goal = float(n * target)

    def evaluate(x):
        loss = []
        for _, count, pi, delta, alpha in rows:
            d, _ = point(pi, delta, alpha, x)
            if d <= 0:
                return float("inf")
            if d < min(delta, 1):
                loss.append(count * (pi * (delta - d)) ** 2 / (d * (1 - d)))
        return fsum(loss)

    lo = 0.0
    hi = 1.0
    for _ in range(60):
        if evaluate(hi) >= goal:
            break
        hi *= 2
    for _ in range(36):
        x = (hi + lo) / 2
        if evaluate(x) > goal:
            hi = x
        else:
            lo = x
    bits = 80
    scale = 1 << bits
    if not isfinite(hi):
        return Fraction()
    nums = {
        key: int(scale * point(pi, delta, alpha, hi)[1])
        for key, _, pi, delta, alpha in rows
    }
    witness = cert.Certificate(
        bits, int(hi * scale), tuple(nums.get(k, 0) for k in entries)
    )
    if not witness.x:
        return Fraction()
    intercept = cert._verify(entries, Fraction(), witness) / n
    return max(Fraction(), (intercept - target) * Fraction(scale, witness.x) ** 2)
