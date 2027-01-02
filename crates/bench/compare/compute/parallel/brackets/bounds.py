"""A second audit of the unmodified two-state schedules, including policy evaluation."""

import math
import sys
from functools import cache
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "temporal"
sys.path.insert(0, str(SOURCE))

import screen as first
from screen import DEPTHS, Entry, accuracy, cost, opportunity, oracle
from screen import s as model


@cache
def divisor(prior):
    if not 0 < prior < 1:
        raise ValueError("a binary prior needs both actions")
    if prior == 0.5:
        return 4.0
    return (math.cbrt(prior) + math.cbrt(1 - prior)) ** 3


def value_width(rows, local, guess):
    """Each residual at j enters the value at j-1 through the earlier transition."""
    if len(rows) != len(local) or len(local) != len(guess) or guess[-1] != 1:
        raise ValueError("expected equal nonempty chains with terminal difference one")
    errors = [0.0] * len(rows)
    for j in range(1, len(rows)):
        left, right = local[j]
        mass = max(max(r.transition) for r in rows[j - 1])
        errors[j - 1] = mass * abs(guess[j - 1] - (right.raw - left.raw))
    while len(errors) > 1:
        errors = [errors[i] + errors[i + 1] for i in range(0, len(errors), 2)]
    return errors[0]


def revise(rows, local, guess, penalty, original):
    bounds = [
        tuple(
            (min(1.0, gap / (penalty * divisor(r.prior))), gap)
            for r, (_, gap) in zip(pair, old, strict=True)
        )
        for pair, old in zip(rows, original.bounds, strict=True)
    ]
    return model.Report(original.decisions, bounds, value_width(rows, local, guess))


class Returns(NamedTuple):
    gain: float
    loss: float
    root_error: float
    bound: float

    def worst(self):
        return max(self.gain, self.loss)


def evaluate_policy(rows, choices, reference):
    """Pay out the approximate policy on exact transitions, starting at every state."""
    left, right = 0.0, 1.0
    gain = loss = bound = 0.0
    for pair, predicted, truth in zip(
        reversed(rows), reversed(choices), reversed(reference), strict=True
    ):
        values = []
        local = 0.0
        for row, (_, p, _), (_, optimal, gap) in zip(
            pair, predicted, truth, strict=True
        ):
            q = [
                r + (1 - a) * left + a * right
                for r, a in zip(row.rewards, row.transition, strict=True)
            ]
            values.append((1 - p) * q[0] + p * q[1])
            local = max(local, abs(p - optimal) * abs(gap))
        bound += local
        left, right = values
        errors = (left - truth[0][0], right - truth[1][0])
        if not all(map(math.isfinite, (*errors, bound))):
            raise ArithmeticError("nonfinite policy evaluation")
        root = max(map(abs, errors))
        if root > bound + 1e-9:
            raise ArithmeticError("policy error exceeds propagated gap bound")
        gain = max(gain, *errors)
        loss = max(loss, -min(errors))
    return Returns(gain, loss, root, bound)


def schedules(h, family):
    for method, steps, initial in first.schedules(h, family):
        counts = set(steps)
        if h in DEPTHS[-2:] and not initial:
            upper = 16 * (h.bit_length() - 1) if method == "Jacobi" else 8
            counts.update(range(upper + 1))
        yield method, counts, initial


class Audit(NamedTuple):
    original: Entry
    revised: Entry
    returns: Returns


def compare(family, h, inverse):
    rows = model.model(family, h)
    penalty = 1 / inverse
    reference = oracle.solve(family, h, inverse)
    serial, suffix = model.induction(rows, penalty)
    change = opportunity(rows, penalty, reference, suffix)

    def record(method, k, initial, local, guess):
        if method == "Serial":
            zero = [((0.0, 0.0), (0.0, 0.0))] * h
            old = new = model.Report(serial, zero, 0.0)
        else:
            old = model.readout(rows, local, guess, penalty)
            new = revise(rows, local, guess, penalty, old)
        outcome = evaluate_policy(rows, new.decisions, reference)
        work = cost(h, method, k)
        score = accuracy(rows, new, reference)
        # The schedule and decisions are identical. Only these two bounds change.
        old_score = score._replace(
            value_bound=old.value_bound,
            probability_bound=max(p for pair in old.bounds for p, _ in pair),
        )
        if (
            score.value_bound > old_score.value_bound + 1e-9
            or score.probability_bound > old_score.probability_bound + 1e-9
        ):
            raise ArithmeticError("new bound exceeds old bound")
        item = Entry(family, h, inverse, method, k, initial, change, score, work)
        return Audit(item._replace(score=old_score), item, outcome)

    yield record("Serial", 0, 0, None, None)
    full = model.solve_rows(rows, suffix, penalty, "Jacobi")
    yield record("Jacobi", h - 1, 0, full, suffix)
    for method, steps, initial in schedules(h, family):
        guess = [initial] * (h - 1) + [1.0]
        last = max(steps)
        for k in range(last + 1):
            rule = method if k < last else "Jacobi"
            local = model.solve_rows(rows, guess, penalty, rule)
            if k in steps:
                yield record(method, k, initial, local, guess)
            if k < last:
                guess = model.update(local, guess, method)


def deadlines(h, k):
    if k not in (4, 8) or h not in DEPTHS[-2:]:
        raise ValueError("outside the fixed long-horizon comparison")
    work = k * (3 * h - 3) // h
    stages = 2 * k * (h.bit_length() - 1)
    return work, stages
