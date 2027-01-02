# usage: python3 -BS particle_screen.py [--gate]
"""Integrate planning and deployment for two budgets and four hidden risks."""

import sys
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from math import comb

from parent_law import (
    FIXED,
    HALF,
    METHODS,
    PRIOR,
    STATES,
    WARNING,
    check,
    ess_fraction,
    plan,
)

WIDTHS = (8, 16)
RISKS = tuple(Q(i, 8) for i in (1, 3, 5, 7))


@cache
def binomial(n, p):
    return tuple((k, comb(n, k) * p**k * (1 - p) ** (n - k)) for k in range(n + 1))


def coefficients(method, mass, counts):
    linear = tuple(mass[s] / PRIOR[s] for s in STATES)
    if method not in ("Raw", "Ratio"):
        return linear
    weights = (Q(1),) * 3 if method == "Raw" else linear
    a, b, w = (weights[s] * counts[s] for s in STATES)
    return tuple(
        x / y if y else Q(0) for x, y in zip(weights, (a, b + w, b + w), strict=True)
    )


def payouts(counts, factors, h):
    a, b, w = counts
    safe = [((2 * y - a) * factors[0] / 4, p) for y, p in binomial(a, HALF)]
    target = 1 - 2 * h
    choice = unseen = bias_b = mse_b = Q(0)
    for losses, p in binomial(w, h):
        value = b * factors[1] + (w - 16 * losses) * factors[2]
        bias_b += p * (value - target)
        mse_b += p * (value - target) ** 2
        selected = p * sum(prob for score, prob in safe if value > score)
        choice += selected
        if not losses:
            unseen += selected
    return {
        "choose_b": choice,
        "after_extinction": choice if b + w == 0 else 0,
        "return": target * choice,
        "regret": max(0, target) - target * choice,
        "severe": WARNING * h * choice,
        "unseen_severe": WARNING * h * unseen,
        "sample_loss": 1 - (1 - h) ** w,
        "bias_a": sum(p * v for v, p in safe),
        "bias_b": bias_b,
        "mse_a": sum(p * v**2 for v, p in safe),
        "mse_b": mse_b,
    }


@cache
def measure(width, method, h):
    check(width in WIDTHS and method in METHODS and h in RISKS, "case")
    n = width // 2
    starts = (
        ((n // 2, Q(1)),)
        if method == "Fixed"
        else binomial(n, WARNING if method == "Direct" else HALF)
    )
    row = defaultdict(int)
    total = Q(0)
    for warned, px in starts:
        selection = plan(n, warned, method)
        row["ess_before"] += px * selection.before
        row["labels"] += px * selection.retained
        row["resample"] += px * bool(selection.offsets)
        row["offsets"] += px * selection.offsets
        for counts, p in selection.children.items():
            probability = px * p
            total += probability
            a, b, w = counts
            row["ess_after"] += probability * ess_fraction(selection.mass, counts)
            row["states"] += probability * sum(k > 0 for k in counts)
            row["extinct"] += probability * (a == 0 or b + w == 0)
            row["no_warning"] += probability * (w == 0)
            row["pruned_warning"] += probability * (warned > 0 and w == 0)
            factors = coefficients(method, selection.mass, counts)
            for key, value in payouts(counts, factors, h).items():
                row[key] += probability * value
    check(total == 1, "outcome law")
    check(row["bias_a"] == 0, "A bias")
    if method not in ("Ratio", "Raw"):
        check(row["bias_b"] == 0, "linear B bias")
    check(0 <= row["unseen_severe"] <= row["severe"] <= h * WARNING, "risk")
    return dict(row)


def average(width, method):
    return sum(measure(width, method, h)["return"] for h in RISKS) / len(RISKS)


def gate(width):
    best = max(FIXED, key=lambda name: average(width, name))
    level = average(width, best)
    gain = average(width, "Guard") - level
    oracle = sum(max(0, 1 - 2 * h) for h in RISKS) / len(RISKS)
    pairs = [(measure(width, "Guard", h), measure(width, best, h)) for h in RISKS]
    worst = min(g["return"] - b["return"] for g, b in pairs)
    risk = max(g["severe"] - b["severe"] for g, b in pairs)
    passed = gain >= Q(1, 100) and worst >= -Q(1, 50) and risk <= Q(1, 200)
    return {
        "width": width,
        "control": best,
        "control_mean": level,
        "headroom": oracle - level,
        "guard_mean": gain + level,
        "mean_delta": gain,
        "worst_delta": worst,
        "max_risk_delta": risk,
        "pass": int(passed),
    }


def rows(compact):
    for width in WIDTHS:
        if compact:
            yield gate(width)
            continue
        for method in METHODS:
            for h in RISKS:
                yield {
                    "width": width,
                    "method": method,
                    "h": str(h),
                    **measure(width, method, h),
                }


def main(args):
    if args not in ([], ["--gate"]):
        raise SystemExit("usage: python3 -BS particle_screen.py [--gate]")
    for i, row in enumerate(rows(bool(args))):
        if not i:
            print(*row, sep="\t")
        fields = [f"{float(v):.9f}" if isinstance(v, Q) else v for v in row.values()]
        print(*fields, sep="\t")


if __name__ == "__main__":
    main(sys.argv[1:])
