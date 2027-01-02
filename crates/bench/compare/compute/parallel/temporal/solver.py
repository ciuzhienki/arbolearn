"""Two-state recursive posterior improvement on an immutable sequence of models."""

from math import hypot, isfinite, sqrt
from typing import NamedTuple

FAMILIES = {
    "Reset": (0.25, 0.5, 0.5, 0.75),
    "Stay": (0.0, 1 / 64, 63 / 64, 1.0),
    "Flip": (1.0, 63 / 64, 1 / 64, 0.0),
    "Wait": (0.0, 0.0, 0.0, 1.0),
    "Switch": (0.0, 1.0, 1.0, 0.0),
}


class Row(NamedTuple):
    prior: float
    rewards: tuple[float, float]
    transition: tuple[float, float]


class Decision(NamedTuple):
    raw: float
    probability: float
    gap: float
    slope: float


def model(family, horizon):
    """One-step rewards and transition probabilities, from the first decision."""
    if family not in FAMILIES or type(horizon) is not int or horizon < 1:
        raise ValueError("unknown family or empty horizon")
    p = FAMILIES[family]

    def row(t, s):
        if family == "Switch":
            sign = 1 if t // 17 % 2 == 0 else -1
            reward = s * (sign / 16 + ((13 * t) % 11 - 5) / 256)
            prior = 0.5
            rewards = (reward, reward - 0.5)
        elif family == "Wait":
            prior = 0.5
            rewards = (0.0, -s / (4 * horizon))
        else:
            prior = (1 + (5 * t + 3 * s) % 7) / 8
            rewards = tuple(
                ((17 * t + 11 * s + 7 * a) % 23 - 11) / 16 for a in range(2)
            )
        return Row(prior, rewards, p[2 * s : 2 * s + 2])

    return tuple((row(t, 0), row(t, 1)) for t in range(horizon))


def policy(q0, q1, prior, penalty, *, derivative=True):
    """Return raw payoff, probability of action one, and derivative in its score."""
    if not (0 < prior < 1 and 0 < penalty and isfinite(penalty)):
        raise ValueError("require full prior support and a finite positive penalty")
    gap = abs(q1 - q0)
    if not isfinite(gap):
        raise ValueError("nonfinite or unrepresentable gap")
    if gap == 0:
        return q0, prior, prior if derivative else None
    prefer_one = q1 > q0
    p, other = (prior, 1 - prior) if prefer_one else (1 - prior, prior)
    # Scale the quadratic before solving it. Compute the small probability
    # directly where the reciprocal posterior strongly favors the winner.
    if gap <= penalty:
        a = gap / penalty
        mass = 2 * p / (1 - a + hypot(1 - a, 2 * sqrt(a) * sqrt(p)))
        rest = other / (1 + a * mass)
        raw = min(q0, q1) + mass * gap
    else:
        b = penalty / gap
        mass = ((1 - b) + hypot(1 - b, 2 * sqrt(b) * sqrt(p))) / 2
        rest = b * other / (mass + b)
        raw = max(q0, q1) - rest * gap
    # The derivative weights are proportional to squared posterior over prior.
    one, zero = (mass, rest) if prefer_one else (rest, mass)
    if not derivative:
        return raw, one, None
    u, v = one / sqrt(prior), zero / sqrt(1 - prior)
    slope = (u / hypot(u, v)) ** 2
    if not all(map(isfinite, (raw, one, slope))):
        raise ArithmeticError("invalid local solve")
    return raw, one, slope


def at(row, x, penalty, method="Newton"):
    a, b = row.transition
    q0 = row.rewards[0] + a * x
    q1 = row.rewards[1] + b * x
    raw, probability, weight = policy(
        q0, q1, row.prior, penalty, derivative=method == "Newton"
    )
    if method == "Posterior":
        weight = probability
    elif method == "Midpoint":
        weight = 0.5
    elif method == "Jacobi":
        return Decision(raw, probability, q1 - q0, 0.0)
    elif method != "Newton":
        raise ValueError(method)
    return Decision(raw, probability, q1 - q0, a + (b - a) * weight)


def induction(rows, penalty):
    """Return all exact suffix inputs for the saturated Jacobi control."""
    result, suffix = [], []
    c, x = 0.0, 1.0
    for pair in reversed(rows):
        suffix.append(x)
        left, right = (at(row, x, penalty, "Jacobi") for row in pair)
        result.append(tuple((c + v.raw, v.probability, v.gap) for v in (left, right)))
        c, x = c + left.raw, right.raw - left.raw
    return result[::-1], suffix[::-1]


def serial(rows, penalty):
    """Work-efficient backward induction. No simultaneous guess or scan."""
    return induction(rows, penalty)[0]


def compose(first, second):
    """Apply the later time interval first."""
    a, b = first
    c, d = second
    return a + b * c, b * d


def inputs(maps, terminal):
    """Exclusive suffix scan. Each level is an independent batch of scalar pairs."""
    n = len(maps)
    if n == 0 or n & (n - 1):
        raise ValueError("expected a power of two")
    if n == 1:
        return [terminal]
    levels = [maps]
    while len(levels[-1]) > 2:
        layer = levels[-1]
        levels.append(
            [compose(layer[i], layer[i + 1]) for i in range(0, len(layer), 2)]
        )
    values = [terminal]
    for layer in reversed(levels):
        out = []
        for i, value in enumerate(values):
            a, b = layer[2 * i + 1]
            out.extend((a + b * value, value))
        values = out
    return values


def solve_rows(rows, guess, penalty, method="Newton"):
    return [
        (at(left, x, penalty, method), at(right, x, penalty, method))
        for (left, right), x in zip(rows, guess, strict=True)
    ]


def update(local, guess, method):
    if method == "Jacobi":
        return [r.raw - l.raw for l, r in local[1:]] + [1.0]
    if method not in ("Newton", "Posterior", "Midpoint"):
        raise ValueError(method)
    maps = []
    for (left, right), x in zip(local, guess, strict=True):
        gradient = right.slope - left.slope
        maps.append((right.raw - left.raw - gradient * x, gradient))
    return inputs(maps, 1.0)


class Report(NamedTuple):
    decisions: list
    bounds: list
    value_bound: float


def readout(rows, local, guess, penalty):
    """Recover the common offset and propagate residuals with independent scans."""
    if guess[-1] != 1.0:
        raise ValueError("wrong terminal difference")
    maps = []
    for i, ((left, right), (a, b)) in enumerate(zip(local, rows, strict=True)):
        residual = abs(right.raw - left.raw - guess[i - 1]) if i else 0.0
        k = max(abs(p - q) for p in a.transition for q in b.transition)
        maps.append((residual, k))
    errors = inputs(maps, 0.0)
    offsets = inputs([(left.raw, 1.0) for left, _ in local], 0.0)
    decisions, bounds, contributions = [], [], []
    for pair, result, err, offset in zip(rows, local, errors, offsets, strict=True):
        decisions.append(tuple((offset + d.raw, d.probability, d.gap) for d in result))
        gaps = [abs(row.transition[1] - row.transition[0]) * err for row in pair]
        bounds.append(tuple((min(1.0, width / penalty), width) for width in gaps))
        contributions.append(max(max(r.transition) for r in pair) * err)
    while len(contributions) > 1:
        contributions = [
            contributions[i] + contributions[i + 1]
            for i in range(0, len(contributions), 2)
        ]
    return Report(decisions, bounds, contributions[0])


def snapshots(rows, penalty, method, steps, *, initial=0.0):
    """Yield fixed schedules while sharing identical prefixes during the audit."""
    if not steps or any(type(k) is not int or k < 0 for k in steps):
        raise ValueError("expected nonnegative update counts")
    guess = [initial] * (len(rows) - 1) + [1.0]
    last = max(steps)
    for k in range(last + 1):
        # At the last wave no new derivative is needed. Earlier diagnostic
        # readouts can share all of their local predictions with an update.
        local = solve_rows(rows, guess, penalty, method if k < last else "Jacobi")
        if k in steps:
            yield k, readout(rows, local, guess, penalty)
        if k < last:
            guess = update(local, guess, method)
