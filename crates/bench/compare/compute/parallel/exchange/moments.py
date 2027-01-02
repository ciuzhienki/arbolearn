"""Exact finite recurrences up to arithmetic rounding. These are offline oracles."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    # X=(I-p)W and U=1-W. W is the product of a positive group.
    x: float
    xx: float
    u: float
    uu: float
    xu: float
    accepted: float
    accepted_second: float
    fractional: float
    live: float


def step(p, a, b):
    """For each label supply E[W], E[W²], Pr(W=1), Pr(0<W<1)."""
    r = 1 - p
    w = r * a[0] + p * b[0]
    square = r * a[1] + p * b[1]
    x = p * r * (b[0] - a[0])
    return Step(
        x,
        p * r * (p * a[1] + r * b[1]),
        1 - w,
        1 - 2 * w + square,
        x - p * r * (b[1] - a[1]),
        w,
        p * b[0],
        r * a[3] + p * b[3],
        1 - r * a[2] - p * b[2],
    )


@dataclass
class Packet:
    # Means, second moments, and cross moments of ordered scores centered on p.
    f: float = 0
    ff: float = 0
    fr: float = 0
    fd: float = 0
    d: float = 0
    dd: float = 0
    # Mixed terminal terms include zeros whenever the packet stays within budget.
    fall: float = 0
    live: float = 0
    # Work.
    groups: float = 0
    zero: float = 0
    calls: float = 0
    uniforms: float = 0

    def add(self, mass, k, s, child):
        self.f += mass * (s.x + s.u * child.f)
        self.ff += mass * (s.xx + 2 * s.xu * child.f + s.uu * child.ff)
        # At any remaining capacity E[R'] = E[F'] by permutation symmetry.
        self.fr += mass * (
            s.x * child.f + s.xx * child.d + s.u * child.fr + s.xu * child.fd
        )
        self.fd += mass * (s.xu * child.d + s.uu * child.fd)
        self.d += mass * s.u * child.d
        self.dd += mass * s.uu * child.dd
        self.fall += mass * s.u * child.fall
        self.live += mass * s.live * child.live
        self.groups += mass * (1 + child.groups)
        self.zero += mass * child.zero
        self.calls += mass * (k + child.calls)
        self.uniforms += mass * (s.fractional + child.uniforms)


class Counts:
    """Accumulate label-one counts by number of positive successes."""

    def __init__(self, b, stop):
        self.prob = [stop] + [0] * b
        self.total = [0] * (b + 1)
        self.square = [0] * (b + 1)

    def add(self, mass, s, child):
        hit = mass * s.accepted
        plus = mass * s.accepted_second
        miss = mass * s.u
        for i, (prob, a, aa) in enumerate(
            zip(child.prob, child.total, child.square, strict=True)
        ):
            self.prob[i] += miss * prob
            self.prob[i + 1] += hit * prob
            self.total[i] += miss * a
            self.total[i + 1] += hit * a + plus * prob
            self.square[i] += miss * aa
            self.square[i + 1] += hit * aa + plus * (prob + 2 * a)

    def moments(self, p):
        if not math.isclose(sum(self.prob), 1, abs_tol=1e-12, rel_tol=1e-12):
            raise ArithmeticError("lost count mass")
        mean = p * self.prob[0] + math.fsum(
            x / n for n, x in enumerate(self.total[1:], 1)
        )
        second = p * p * self.prob[0] + math.fsum(
            x / (n * n) for n, x in enumerate(self.square[1:], 1)
        )
        return mean, second


@dataclass(frozen=True)
class Law:
    mean: float
    second: float
    terminal: float
    draws: float
    uniforms: float

    def error(self, reference, p, sampled):
        # "second" already includes a random terminal zero. The prior on overrun is exact.
        variance = self.second - self.mean**2
        if variance < -1e-12 or self.second > self.mean + 1e-12:
            raise ArithmeticError("invalid second moment")
        return math.sqrt(
            max(0, variance)
            + (reference - self.mean) ** 2
            + (self.terminal * p * (1 - p) if sampled else 0)
        )


def laws(p, pmf, factors):
    """Return all prefix budgets. Compute joint forward and backward moments only once."""
    packets = []
    counts = []
    zero_second = []
    for b in range(len(pmf)):
        overrun = max(0, 1 - math.fsum(pmf[: b + 1]))
        stop = pmf[0] + overrun
        t = Packet(d=stop, dd=stop, zero=pmf[0], fall=overrun, live=overrun)
        n = Counts(b, stop)
        zero = pmf[0]
        for k in range(1, b + 1):
            mass = pmf[k]
            if not mass:
                continue
            s = factors[k]
            t.add(mass, k, s, packets[b - k])
            n.add(mass, s, counts[b - k])
            zero += mass * s.uu * zero_second[b - k]
        packets.append(t)
        counts.append(n)
        zero_second.append(zero)
        common = p * p + 2 * p * t.f + p * (1 - p) * zero
        regular = max(0, t.dd - zero)
        draws = t.groups + t.zero
        first = Law(p + t.f, common + t.ff, regular, draws + t.live, 0)
        ends = Law(p + t.f, common + (t.ff + t.fr) / 2, regular, draws + t.live, 0)
        x, xx = n.moments(p)
        y = xx + p * (1 - p) * (n.prob[0] - t.fall)
        share = Law(x, y, t.fall, draws + t.fall, t.uniforms)
        yield t, {"First": first, "Ends": ends, "Share": share}
