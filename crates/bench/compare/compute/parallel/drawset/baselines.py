"""One-batch controls for positive integer priors and deterministic scores.

All actions are unknown and have unit price. No input is a game record.
See baselines.md for output contracts and the units of each statistic.
"""

from fractions import Fraction
from math import fsum, isfinite, log, log1p


def _weights(items):
    values = tuple(items)
    if not values or any(type(x) is not int or x < 1 for x in values):
        raise ValueError("expected a nonempty sequence of positive integers")
    return values


def _order(prior, k):
    if type(k) is not int or k < 1:
        raise ValueError("expected a positive integer draw count")
    p = _weights(prior)
    return p, sorted(range(len(p)), key=lambda i: (-p[i], i))


def _costs(p, order, k):
    total = sum(p)
    scale = total**k
    missed = [(total - p[i]) ** k for i in order]
    rows = len(p) * scale - sum(missed)
    result = [Fraction(rows, scale)]
    for increment in missed:
        rows += increment
        result.append(Fraction(rows, scale))
    return result


def cost(prior, k, h):
    """Expected distinct rows for the first h actions plus k independent prior draws."""
    p, order = _order(prior, k)
    if type(h) is not int or not 0 <= h <= len(p):
        raise ValueError("invalid prefix size")
    return _costs(p, order, k)[h]


def _choose(costs, budget):
    if (
        type(budget) not in (int, float, Fraction)
        or (type(budget) is float and not isfinite(budget))
        or budget < costs[0]
    ):
        raise ValueError("expected a finite budget covering k prior draws")
    return max(i for i, v in enumerate(costs) if v <= budget)


def head(prior, k, budget):
    """Largest affordable prefix by descending prior, then ascending index."""
    p, order = _order(prior, k)
    return _choose(_costs(p, order, k), budget)


def _floor(scores, queries):
    """Minimize the support-based variance bound given only the sum of rates."""
    if queries == len(scores):
        return 0.0
    a, b = queries.as_integer_ratio()
    total = remaining = sum(scores)
    squares = sum(x * x for x in scores)
    for x in sorted(scores, reverse=True):
        if x * a < remaining * b:
            return (remaining**2 * b - squares * a) / (a * total**2)
        remaining -= x
        squares -= x * x
        a -= b
    raise ArithmeticError("no unsaturated coordinate")


def _improvement(p, s, selected):
    """Return the raw and regularized improvements multiplied by beta."""
    total = sum(p)
    ph = sum(p[i] for i in selected)
    sh = sum(s[i] for i in selected)
    raw, regularized = [], []
    for i in selected:
        x, y = ph * s[i], sh * p[i]
        delta = x - y
        ratio = log1p(delta / y) if 2 * abs(delta) < y else log(x) - log(y)
        raw.append(delta / (total * sh) * ratio)
        # Subtract a zero-mean linear term before summing near-equal policies.
        if 1000 * abs(delta) < y:
            u = delta / y
            remainder = fsum((-u) ** j / j for j in range(2, 8))
            regularized.append(p[i] / total * remainder)
        else:
            regularized.append(delta / (total * sh) - p[i] / total * ratio)
    return fsum(raw), max(0.0, fsum(regularized))


def estimates(prior, scores, k, queries):
    """Summarize a complete reference vector at a fixed expected row budget.

    The prefix depends only on prior, k, and queries. Pass the exact expected cost from moments for a discrete budget decision.
    """
    p, order = _order(prior, k)
    s = _weights(scores)
    n = len(p)
    if len(s) != n:
        raise ValueError("unaligned scores")
    costs = _costs(p, order, k)
    h = _choose(costs, queries)
    if queries > n:
        raise ValueError("more expected distinct queries than actions")
    selected = order[:h]
    pt, st = sum(p), sum(s)
    ph, sh = sum(p[i] for i in selected), sum(s[i] for i in selected)
    error = (
        sum((x * st - y * pt) ** 2 for x, y in zip(p, s, strict=True)) / (pt * st) ** 2
    )
    inside = sum(s[i] ** 2 for i in selected) * (ph * st - pt * sh) ** 2
    outside = sum((p[i] * st - s[i] * pt) ** 2 for i in order[h:])
    head_error = (inside + outside * sh**2) / (pt * st * sh) ** 2 if h else error
    lift, objective = _improvement(p, s, selected)
    full_lift, full_objective = _improvement(p, s, order)
    paid, scale = queries.as_integer_ratio()
    scale *= n
    skipped = scale - paid
    slack = min(
        (s[i] * pt * scale - p[i] * st * skipped) / (p[i] * st * scale) for i in order
    )
    return {
        "h": h,
        "head_cost": costs[h],
        "head_mass": ph / pt,
        "target_mass": sh / st,
        "prior_mse": error,
        "sample_mse": (st**2 - sum(x * x for x in s)) / (k * st**2),
        "support_floor": _floor(s, queries),
        "dense_rate": paid / scale,
        "mixed_mse": skipped / scale * error,
        "corrected_mse": skipped / paid * error,
        "simplex_slack": slack,
        "head_mse": head_error,
        "head_lift": lift,
        "target_lift": full_lift,
        "head_objective": objective,
        "target_objective": full_objective,
    }


def moments(lo, hi, scores, k):
    """Expected work and squared label errors for the ticket-list teacher."""
    lower, upper, s = map(_weights, (lo, hi, scores))
    if type(k) is not int or k < 1 or len(lower) != len(upper) or len(s) != len(lower):
        raise ValueError("expected aligned vectors and a positive draw count")
    base, total = sum(lower), sum(s)
    squares = sum(x * x for x in s)
    rates, floor, variance, stop = [], [], [], []
    for a, b, w in zip(lower, upper, s, strict=True):
        if not a <= w <= b or a == b:
            raise ValueError("expected unknown coordinates within bounds")
        miss, scale = (base - a) ** k, (base - a + b) ** k
        rates.append(Fraction(scale - miss, scale))
        floor.append(w * w * miss / (total**2 * (scale - miss)))
        # Variance recursion with acceptance probability (w-a)/(b-a).
        # Clearing the score denominator avoids subtracting almost equal moments.
        distance = total**2 - 2 * total * w + squares
        variance.append((a * (b - a) + (w - a) ** 2) * distance / ((b - a) * total**2))
        stop.append((w - a) * (2 * b - a - w) / (b - a))
    return {
        "queries": sum(rates),
        "inclusion_floor": fsum(floor),
        "teacher_mse": fsum(variance) / ((base + fsum(stop)) * k),
        "tickets": k * sum(upper) / base,
    }
