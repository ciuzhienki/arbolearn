"""Check gap distributions by integer sums and ordered comparisons."""
# usage: check.py

import argparse
import csv
from bisect import bisect_left, bisect_right
from fractions import Fraction
from itertools import product
from pathlib import Path

TICK = 1 << 36


def trace(case, tape, arm):
    # Every number here is dyadic. Charge the last state to the final step.
    if case == "Even":
        u, v = tape
        return [(arm, u)], [0, TICK * arm * (1 - (u + v) ** 2)]
    if case == "Reverse":
        return [], [TICK * (tape[0] * (2 * arm - 1)) + arm * (TICK // 4)]
    states, costs = [], []
    x = 1.0
    for i, w in enumerate(tape):
        u = -arm if not i else -0.5 * x
        costs.append((7 / 8) ** i * (x * x + 0.25 * u * u))
        x = (0.75 * x + u) * (1 + 0.25 * w if case == "Scale" else 1) + 0.5 * w
        if case == "Clip":
            x = min(1.0, max(-1.0, x))
        states.append(x)
    costs[-1] += (7 / 8) ** len(tape) * x * x
    ticks = [-TICK * y for y in costs]
    if not all(y.is_integer() for y in ticks):
        raise ArithmeticError("insufficient resolution")
    return states[:-1], list(map(int, ticks))


def samples(case, h):
    signs = list(product((-1, 1), repeat=h))
    if case == "Reverse" and h != 1:
        raise ValueError("reverse horizon")
    a, b = [[trace(case, t, i) for t in signs] for i in (0, 1)]
    n = len(a)
    x, y = [[sum(t[1]) for t in group] for group in (a, b)]
    gap = [v - u for u, v in zip(x, y, strict=True)]

    def sums(seq, k):
        return list(map(sum, product(seq, repeat=k)))

    def opposite(seq):
        return [u + v for u, v in zip(seq, reversed(seq), strict=True)]

    def truncate(p, q):
        # Once the states meet, the two remaining returns cancel.
        for j, (s, t) in enumerate(zip(p[0], q[0], strict=True), 1):
            if s == t:
                return sum(q[1][:j]) - sum(p[1][:j])
        return sum(q[1]) - sum(p[1])

    meet = [truncate(u, v) for u in a for v in b]
    plain, corrected = [], []
    for i, j, k in product(range(n), repeat=3):
        total = gap[i] + gap[-1 - i] + gap[j] + gap[k]
        plain.append(total)
        weight = sum(
            u * (v + w) for u, v, w in zip(signs[i], signs[j], signs[k], strict=True)
        )
        corrected.append(2 * h * total - weight * (gap[i] - gap[-1 - i]))
    at_zero = [sum(trace(case, (0,) * h, i)[1]) for i in (0, 1)]
    return Fraction(sum(gap), n * TICK), {
        "Independent": (sums(y, 4), sums([-z for z in x], 4), 4),
        "Shared": (sums(gap, 2), sums(gap, 2), 4),
        "XDD": (sums(meet, 2), sums(meet, 2), 4),
        "SharedPairs": (opposite(gap), opposite(gap), 4),
        "SeparatePairs": (sums(opposite(y), 2), sums(opposite([-z for z in x]), 2), 4),
        "Pilot": (plain, [0], 4),
        "Projection": (corrected, [0], 8 * h),
        "MeanModel": ([at_zero[1]], [-at_zero[0]], 1),
    }


def metrics(target, left, right, scale):
    unit = TICK * scale

    def stats(xs):
        m = Fraction(sum(xs), len(xs) * unit)
        return m, Fraction(sum(x * x for x in xs), len(xs) * unit**2) - m * m

    a, u = stats(left)
    b, v = stats(right)
    values = sorted(right)
    n = len(left) * len(right)
    low = sum(bisect_left(values, -x) for x in left)
    high = sum(bisect_right(values, -x) for x in left)
    wrong = high if target > 0 else (n - high if target < 0 else 0)
    other = low if target > 0 else (n - low if target < 0 else 0)
    return (
        a + b - target,
        u + v,
        Fraction(high - low, n),
        Fraction(wrong, n),
        abs(target) * Fraction(wrong, n),
        abs(target) * Fraction(other, n),
        abs(target) * Fraction(wrong + other, 2 * n),
    )


def verify(folder):
    expected = {}
    for case, h in [
        *product(("Linear", "Clip", "Scale"), (2, 3)),
        ("Even", 2),
        ("Reverse", 1),
    ]:
        target, designs = samples(case, h)
        for name, inputs in designs.items():
            calls = h * (2 if name == "MeanModel" else 8)
            expected[case, str(h), name] = (calls, calls + 1, *metrics(target, *inputs))
    with (folder / "scores.tsv").open() as stream:
        for row in list(csv.reader(stream, delimiter="\t"))[1:]:
            if expected.pop(tuple(row[:3])) != tuple(map(Fraction, row[3:])):
                raise ArithmeticError(row[:3])
    if expected:
        raise ValueError("missing comparison")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    verify(Path(__file__).resolve().parent)
    print("Verified all costs and decision statistics independently")
