"""Deterministic comparisons specified in protocol.md. Print one TSV to stdout."""

import itertools
import math
import sys
from dataclasses import dataclass

from law import law, moments, poisson, tilt

RATES = (2, 8, 16)
CAPS = (0, 2, 8, 32, 128)


@dataclass(frozen=True)
class Case:
    name: str
    second: float
    q: tuple[float, float]
    fixed_second: bool = False

    @property
    def prior(self):
        return (1 - self.second, self.second)


CASES = (
    Case("Even", 0.5, (0.25, 0.75)),
    Case("Rare", 1 / 64, (3 / 8, 7 / 8)),
    Case("Low", 0.5, (1 / 16, 3 / 16)),
    Case("Noise", 0.5, (3 / 8, 0.5), True),
    Case("Tied", 0.5, (0.5, 0.5), True),
)


def outcomes(q, n, fixed):
    if fixed:
        return [(q, 1)]
    return [(k / n, math.comb(n, k) * q**k * (1 - q) ** (n - k)) for k in range(n + 1)]


def split(case, rate, b):
    if b % 2:
        raise ValueError("the split requires an even budget")
    if not b:
        return case.second
    x = outcomes(case.q[0], b // 2, False)
    y = outcomes(case.q[1], b // 2, case.fixed_second)
    return math.fsum(
        u * v * tilt(case.prior, (q0, q1), rate)[1]
        for (q0, u), (q1, v) in itertools.product(x, y)
    )


def single(case, rate, b):
    # Independent proposals with one fresh simulated return each. The full packet costs b.
    def acceptance(i):
        q = case.q[i]
        if i and case.fixed_second:
            return math.exp(rate * (q - 1))
        return q + (1 - q) * math.exp(-rate)

    w = [a * acceptance(i) for i, a in enumerate(case.prior)]
    z = sum(w)
    fail = (1 - z) ** b
    return fail * case.second + (1 - fail) * w[1] / z, fail, (1 - fail) / z


def rows(case, rate, b):
    p, q = case.prior, case.q
    yield "Prior", p[1], 0, 0, None, 0, 1, 0
    yield "Target", tilt(p, q, rate)[1], None, None, None, None, None, None
    yield "Split", split(case, rate, b), b, b, None, b, int(not b), 0
    one, prob, seen = single(case, rate, b)
    yield "Single", one, b, b, prob, seen, b + prob, 0
    m = moments(p, q, b)
    for name, short in (("Batch", False), ("Short", True)):
        result = law(poisson(rate, b), m, sequential=short)
        yield (
            name,
            result.policy(p, q)[1],
            b,
            result.calls,
            result.fallback,
            result.consulted,
            result.proposals,
            result.lengths,
        )


def continuous(rate, b):
    # q(x)=x with uniform proposals. Integrate the yield polynomial by moments.
    m = [1 / (k + 1) for k in range(b + 2)]
    target = 1 / (-math.expm1(-rate)) - 1 / rate
    previous = 0.5
    for name, short in (("Batch", False), ("Short", True)):
        ans = law(poisson(rate, b), m[:-1], sequential=short)
        value = ans.fallback / 2 + math.fsum(
            a * m[k + 1] for k, a in enumerate(ans.coeff)
        )
        if not 0.5 - 1e-10 <= value <= target + 1e-10:
            raise AssertionError("continuous ordering")
        if short and value < previous - 1e-10:
            raise AssertionError("sequential ordering")
        previous = value
        yield (
            name,
            value,
            target,
            ans.calls,
            ans.fallback,
            ans.consulted,
            ans.proposals,
            ans.lengths,
        )


def matrix():
    for case, rate, b in itertools.product(CASES, RATES, CAPS):
        best = case.q[1]
        gap = best - case.q[0]
        target = tilt(case.prior, case.q, rate)[1]
        for method, hit, cap, used, fall, seen, props, draws in rows(case, rate, b):
            regret = gap * (1 - hit)
            distance = abs(hit - target)
            if method in ("Batch", "Short") and (
                distance > fall + 1e-10
                or not case.second - 1e-10 <= hit <= target + 1e-10
            ):
                raise AssertionError("incorrect packet policy")
            yield (
                case.name,
                rate,
                b,
                method,
                hit,
                1 if not gap else hit,
                best - regret,
                regret,
                1 - hit if gap >= 0.5 else 0,
                distance,
                cap,
                used,
                fall,
                seen,
                None if seen is None else max(0, used - seen),
                props,
                draws,
            )


def emit(row):
    def show(x):
        if x is None:
            return "-"
        return f"{x:.12g}" if isinstance(x, float) else str(x)

    print(*(show(x) for x in row), sep="\t")


def main(options):
    if options == ["--continuous"]:
        emit(
            (
                "rate",
                "B",
                "method",
                "value",
                "target",
                "used",
                "fallback",
                "consulted",
                "proposals",
                "lengths",
            )
        )
        for rate, b in itertools.product(RATES, CAPS):
            for row in continuous(rate, b):
                emit((rate, b, *row))
    elif not options:
        emit(
            (
                "case",
                "rate",
                "B",
                "method",
                "second",
                "optimal",
                "return",
                "regret",
                "severe",
                "TV",
                "charged",
                "used",
                "fallback",
                "consulted",
                "speculative",
                "proposals",
                "lengths",
            )
        )
        for row in matrix():
            emit(row)
    else:
        raise SystemExit("usage: compare.py [--continuous]")


if __name__ == "__main__":
    main(sys.argv[1:])
