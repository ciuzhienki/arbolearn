"""Finite work laws. Only this offline oracle has access to mean returns."""

import math
from dataclasses import dataclass
from itertools import pairwise


def poisson(rate, cap):
    """Masses of lengths zero through cap. Omitted mass is an overrun."""
    if not math.isfinite(rate) or not 0 <= rate <= 32:
        raise ValueError("reference rate must be in [0, 32]")
    pmf = [math.exp(-rate)]
    for i in range(1, cap + 1):
        pmf.append(pmf[-1] * rate / i)
    return pmf


def visits(failure):
    """Expected number of attempts reached up to each cost, including the first."""
    cap = len(failure) - 1
    exact = [1]
    visits = [1]
    for n in range(1, cap + 1):
        exact.append(sum(failure[k] * exact[n - k] for k in range(1, n + 1)))
        visits.append(visits[-1] + exact[-1])
    return visits


@dataclass(frozen=True)
class Law:
    # On action a the unconditional accepted density relative to p is sum(coeff[k] * q(a)**k). The fallback adds a constant to that density.
    coeff: tuple
    fallback: object
    calls: object
    consulted: object
    proposals: object
    lengths: object

    def density(self, q):
        return self.fallback + sum(c * q**k for k, c in enumerate(self.coeff))

    def policy(self, p, q):
        return tuple(a * self.density(b) for a, b in zip(p, q, strict=True))


def law(pmf, moment, *, sequential=False):
    """Pass E_p q**k for k=0,...,B. This also supports continuous proposals."""
    if not pmf or len(pmf) != len(moment) or moment[0] != 1:
        raise ValueError("length or moment")
    if min(pmf) < 0 or not sum(pmf) <= 1 + 1e-12:
        raise ValueError("length mass")
    if any(not 0 <= m <= prev for prev, m in pairwise(moment)):
        raise ValueError("invalid moments")
    n = len(pmf)
    failure = [0]
    tail = 1
    for k in range(1, n):
        if sequential:
            tail = max(0, tail - pmf[k - 1])
            failure.append(tail * (moment[k - 1] - moment[k]))
        else:
            failure.append(pmf[k] * (1 - moment[k]))
    prefix = visits(failure)
    coeff = tuple(w * h for w, h in zip(pmf, reversed(prefix), strict=True))
    accepted = [w * m for w, m in zip(coeff, moment, strict=True)]
    fallback = 1 - sum(accepted)
    if abs(fallback) < 1e-13 and isinstance(fallback, float):
        fallback = max(fallback, 0.0)
    if not 0 <= fallback <= 1:
        raise ArithmeticError("lost normalization")
    if sequential:
        # Expected clipped completion cost is the sum of survival probabilities.
        alive = 1
        calls = 0
        for b in range(n - 1):
            alive -= sum(
                pmf[k]
                * moment[k]
                * (prefix[b - k] - (prefix[b - k - 1] if b > k else 0))
                for k in range(b + 1)
            )
            calls += alive
    else:
        # A speculative packet ends at a zero or overrun, even after an earlier success.
        planned = visits(pmf)
        calls = sum(k * w * planned[n - 1 - k] for k, w in enumerate(pmf))
    if sequential:
        consulted = calls
        lengths = prefix[-1]
        at_cap = prefix[-1] - (prefix[-2] if n > 1 else 0)
        proposals = lengths + fallback - at_cap * (1 - pmf[0])
    else:
        consulted = sum(k * w for k, w in enumerate(coeff))
        lengths = planned[-1]
        proposals = sum(w * planned[n - 1 - k] for k, w in enumerate(pmf)) + fallback
    return Law(coeff, fallback, calls, consulted, proposals, lengths)


def moments(p, q, cap):
    if not p or not math.isclose(sum(p), 1, rel_tol=1e-14) or min(p) < 0:
        raise ValueError("invalid prior")
    if any(not 0 <= v <= 1 for v in q):
        raise ValueError("invalid return")
    return [1] + [
        sum(a * b**k for a, b in zip(p, q, strict=True)) for k in range(1, cap + 1)
    ]


def tilt(p, q, rate):
    maximum = max(q)
    mass = tuple(a * math.exp(rate * (b - maximum)) for a, b in zip(p, q, strict=True))
    total = sum(mass)
    return tuple(x / total for x in mass)
