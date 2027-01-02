"""Apply fixed accuracy gates to every state and account for schedule costs."""

from math import isfinite
from typing import NamedTuple

from solver import solve_rows

TOLERANCE = 1e-9
STEPS = (0, 1, 2, 4, 8, 16)
DEPTHS = (32, 128, 512, 2048)
RATES = (4, 64, 4096)


class Work(NamedTuple):
    paired_solves: int
    gradients: int
    compositions: int
    applications: int
    sums: int
    joins: int
    stages: int

    def units(self):
        return self.paired_solves + sum(self[2:-1])


def cost(h, method, k):
    if h < 2 or h & (h - 1) or k < 0:
        raise ValueError("invalid schedule")
    depth = h.bit_length() - 1
    if method == "Serial":
        if k:
            raise ValueError("unexpected serial updates")
        return Work(h, 0, 0, 0, 0, 0, h)
    if method not in ("Jacobi", "Newton", "Posterior", "Midpoint"):
        raise ValueError(method)
    extra = k if method != "Jacobi" else 0
    return Work(
        h * (k + 1),
        2 * h * k if method == "Newton" else 0,
        (h - 2) * (extra + 1),
        (h - 1) * (extra + 1),
        2 * h - 3,
        h - 1,
        k + 1 + (2 * depth - 1) * (extra + 1) + depth,
    )


class Variation(NamedTuple):
    changed: int
    slope_change: float


def opportunity(rows, penalty, expected, suffix):
    """Compare initial and correct actions and tangents. Paid only in the audit."""
    n = len(rows)
    initial = solve_rows(rows, [0.0] * (n - 1) + [1.0], penalty)
    target = solve_rows(rows, suffix, penalty)
    count, largest = 0, 0.0
    for pair, after, truth in zip(initial, target, expected, strict=True):
        count += sum(
            (before.gap > 0) != (reference[2] > 0)
            for before, reference in zip(pair, truth, strict=True)
        )
        largest = max(
            largest,
            abs((after[1].slope - after[0].slope) - (pair[1].slope - pair[0].slope)),
        )
    return Variation(count, largest)


class Accuracy(NamedTuple):
    value_error: float
    probability_error: float
    gap_error: float
    value_bound: float
    probability_bound: float
    gap_bound: float
    disagreements: int
    uncertain: int
    structural_ties: int
    tie_changes: int
    worst_regret: float

    def qualifies(self):
        return (
            self.value_bound <= 1e-4
            and self.probability_bound <= 1e-5
            and self.disagreements == 0
        )


def valid(value, probability, gap):
    if not all(map(isfinite, (value, probability, gap))) or not 0 <= probability <= 1:
        raise ArithmeticError("invalid local decision")


def accuracy(model, report, expected):
    worst = [0.0] * 3
    limits = [report.value_bound, 0.0, 0.0]
    wrong = uncertain = tied = changes = 0
    regret = 0.0
    for pair, result, widths, exact in zip(
        model, report.decisions, report.bounds, expected, strict=True
    ):
        for row, decision, (prob, gap), reference in zip(
            pair, result, widths, exact, strict=True
        ):
            valid(*decision)
            valid(*reference)
            for i, (estimate, true, bound) in enumerate(
                zip(decision, reference, (report.value_bound, prob, gap), strict=True)
            ):
                if not (isfinite(bound) and bound >= 0):
                    raise ArithmeticError("unusable error bound")
                error = abs(estimate - true)
                if error > bound + TOLERANCE:
                    raise ArithmeticError(("bound exceeded", i, error, bound))
                worst[i] = max(worst[i], error)
                limits[i] = max(limits[i], bound)
            structural = (
                row.rewards[0] == row.rewards[1]
                and row.transition[0] == row.transition[1]
            )
            tied += structural
            uncertain += (not structural) and abs(decision[2]) <= gap
            changes += (decision[2] == 0) != (reference[2] == 0)
            if (decision[2] > 0) != (reference[2] > 0):
                wrong += 1
                regret = max(regret, abs(reference[2]))
    return Accuracy(*worst, *limits, wrong, uncertain, tied, changes, regret)
