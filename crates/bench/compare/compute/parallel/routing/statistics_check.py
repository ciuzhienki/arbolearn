"""Paired error and return contrasts for individual requests and disjoint pools."""

import math
from functools import cache
from statistics import NormalDist

from pooled import METHODS, REPEATS


def avg(values):
    return math.fsum(values) / len(values)


def error(scores, target):
    return [(value - target) ** 2 for value in scores]


def average_labels(rows, method):
    """Form groups in trial order. Never average the per-request probabilities directly."""
    size = 16
    if len(rows) != REPEATS:
        raise ValueError("incomplete pool")
    result = []
    for start in range(0, len(rows), size):
        block = rows[start : start + size]
        mass = math.fsum(r.mass[method] for r in block)
        score = math.fsum(r.mass[method] * r.scores[method] for r in block)
        result.append(score / mass)
    return result


@cache
def critical(family):
    return NormalDist().inv_cdf(1 - 0.05 / (2 * family))


def interval(differences, family, width, *, identical=False):
    mean = avg(differences)
    if identical:
        if any(differences):
            raise ArithmeticError("wrong structural tie")
        return (0.0,) * 5
    n = len(differences)
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in differences) / (n - 1))
    margin = critical(family) * sd / math.sqrt(n)
    bound = width * math.sqrt(math.log(2 * family / 0.05) / (2 * n))
    return mean, mean - margin, mean + margin, mean - bound, mean + bound


def contrasts(law, n, labels, target, pooled):
    """One family for the original differences and two distinct sensitivity checks."""
    errors = [error(x, target) for x in labels]
    gap = law.optimum - law.reward(0.0)
    ceiling = max(target, 1 - target) ** 2
    for i in range(1, len(labels)):
        pairs = list(zip(errors[0], errors[i], strict=True))
        effects = [a - b for a, b in pairs]
        diff = interval(
            effects,
            240 if pooled else 360,
            2 * ceiling,
            identical=(n == 1 and not pooled),
        )
        gain = (
            math.sqrt(avg(errors[0])) <= 0.8 * math.sqrt(avg(errors[i]))
            and avg(errors[i]) > 0
        )
        yield (
            METHODS[i],
            "pool" if pooled else "error",
            *diff,
            int(gain),
            max(effects),
        )
        if not pooled:
            values = [gap * (a - b) for a, b in zip(labels[0], labels[i], strict=True)]
            pay = interval(values, 360, 2 * gap, identical=n == 1)
            yield (METHODS[i], "return", *pay, "-", min(values))
            scaled = [a - 0.64 * b for a, b in pairs]
            margin = interval(scaled, 180, 1.64 * ceiling)
            yield (METHODS[i], "scaled", *margin, int(gain), max(scaled))


def cell(law, n, labels, target, *, pooled):
    rows = list(contrasts(law, n, labels, target, pooled))
    decision = {r[:2]: r[2:] for r in rows}
    if pooled:
        wins = [
            m
            for m in METHODS[1:]
            if decision[m, "pool"][2] < 0 and decision[m, "pool"][5]
        ]
        return rows, tuple(wins)
    strong = all(
        decision[m, "error"][2] < 0
        and decision[m, "error"][5]
        and decision[m, "return"][1] > 0
        for m in METHODS[1:4]
    )
    strict = strong and all(decision[m, "scaled"][2] < 0 for m in METHODS[1:4])
    return rows, (strong, strict)
