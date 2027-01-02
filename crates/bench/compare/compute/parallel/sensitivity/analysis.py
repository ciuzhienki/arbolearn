"""Estimate errors, deployment returns, and count selection effects by finite sums."""

from math import fsum, sqrt
from typing import NamedTuple

import visits as v

BUDGETS = (4, 8, 16, 32)
PENALTIES = (1 / 8, 1 / 2)
PRIORS = (1 / 8, 1 / 2, 7 / 8)
DEVELOP = ((2, 14), (5, 11), (3, 7), (9, 13))
CASES = {
    "Wide": (4, 12),
    "Close": (7, 9),
    "Low": (1, 9),
    "High": (7, 15),
    "Tie": (8, 8),
}
RULES = (*v.ADAPTIVE, "Even", "Tuned")


class Result(NamedTuple):
    error: float
    bias: float
    label: float
    return_: float
    regret: float
    hit: float
    first_count: float
    redraw: float
    redraw_bias: float


def mean(values):
    values = list(values)
    return fsum(values) / len(values)


def combine(rows):
    return Result(*map(mean, zip(*rows, strict=True)))


def terminal(budget, p, penalty):
    return {
        (n, i, j): v.policy(i / n, j / (budget - n), p, penalty)
        for n, i, j in v.states(budget)
    }


def fixed_losses(a, b, budget, estimates, truth):
    """The MSE and bias of every fixed split. No rollout history is selected."""
    error = {}
    bias = {}
    for n in range(1, budget):
        law = v.fixed(budget, n, a, b)
        if sum(law.values()) != 16**budget:
            raise ArithmeticError("fixed mass")
        diffs = [(w, estimates[h].value - truth.value) for h, w in law.items()]
        error[n] = fsum(w * x**2 for w, x in diffs) / 16**budget
        bias[n] = fsum(w * x for w, x in diffs) / 16**budget
    return error, bias


def tune(budget, p, penalty, estimates):
    losses = []
    for x, y in DEVELOP:
        for a, b in ((x, y), (y, x)):
            truth = v.policy(a / 16, b / 16, p, penalty)
            losses.append(fixed_losses(a, b, budget, estimates, truth)[0])
    scores = {n: mean(r[n] for r in losses) for n in range(1, budget)}
    low = min(scores.values())
    tied = [n for n, cost in scores.items() if cost <= low + v.EPS]
    return min(tied, key=lambda n: (abs(n - budget * p), n))


def evaluate(law, first, a, b, budget, answers, truth, losses):
    """The estimated value and the true payout of the deployed policy can differ."""
    error, bias = losses
    total = 16**budget
    if sum(law.values()) != total:
        raise ArithmeticError("terminal probability")
    sums = [[] for _ in Result._fields]
    for h, weight in law.items():
        n, i, j = h
        est = answers[h]
        delta = est.value - truth.value
        diff = i * (budget - n) - j * n
        paid = a if diff > 0 or (diff == 0 and first) else b
        row = (
            delta**2,
            delta,
            2 * (est.mass - truth.mass) ** 2,
            (b + est.mass * (a - b)) / 16,
            (max(a, b) - paid) / 16,
            int(paid == max(a, b)),
            n,
            error[n],
            bias[n],
        )
        for values, value in zip(sums, row, strict=True):
            values.append(weight * value)
    return Result(*(fsum(x) / total for x in sums))


class Ideal(NamedTuple):
    common_n: float
    known_n: float
    common_linear: float
    known_linear: float
    common_error: float
    known_error: float
    fixed: float
    adaptive: float


def limits(a, b, budget, truth, error, estimates):
    g = truth.slope
    x = g * sqrt(a * (16 - a)) / 16
    y = (1 - g) * sqrt(b * (16 - b)) / 16

    def linear(n):
        return x * x / n + y * y / (budget - n)

    def cost(w1, w2):
        splits = [v.optimal_count(budget, w1, w2, first) for first in (True, False)]
        return mean(splits), mean(map(linear, splits)), mean(error[n] for n in splits)

    n, common, ec = cost(g, 1 - g)
    m, known, ek = cost(x, y)
    actual = {
        h: (estimate.value - truth.value) ** 2 for h, estimate in estimates.items()
    }
    lower = v.floor(a, b, budget, actual)
    if abs(known - min(map(linear, range(1, budget)))) > v.EPS:
        raise ArithmeticError("marginal allocation")
    if not lower <= min(error.values()) + v.EPS:
        raise ArithmeticError("oracle order")
    return Ideal(n, m, common, known, ec, ek, min(error.values()), lower)


def experiment(p, penalty, budgets=BUDGETS):
    """Tune before inspecting evaluation tasks. Reuse each strategy prefix."""
    answers = {k: terminal(k, p, penalty) for k in budgets}
    tuned = {k: tune(k, p, penalty, answers[k]) for k in budgets}
    for case, (a, b) in CASES.items():
        truth = v.policy(a / 16, b / 16, p, penalty)
        losses = {k: fixed_losses(a, b, k, answers[k], truth) for k in budgets}
        results = {k: {} for k in budgets}
        for method in RULES:
            for first in (False, True):
                if method in v.ADAPTIVE:
                    seq = v.histories(a, b, p, penalty, budgets, method, first)
                else:
                    seq = (
                        (k, v.fixed(k, k // 2 if method == "Even" else tuned[k], a, b))
                        for k in budgets
                    )
                for k, law in seq:
                    value = evaluate(law, first, a, b, k, answers[k], truth, losses[k])
                    results[k].setdefault(method, []).append(value)
        for k in budgets:
            ideal = limits(a, b, k, truth, losses[k][0], answers[k])
            result = {m: combine(rows) for m, rows in results[k].items()}
            if any(r.error + v.EPS < ideal.adaptive for r in result.values()):
                raise ArithmeticError("better than known dynamics")
            yield (k, penalty, p, case), result, ideal
