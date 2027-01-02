"""Decimal reference for raw posterior values on finite layered models.

Use Decimal entries in forward layer order. Values include a final layer of known terminal payoffs. Increase precision for small gaps. These examples provide no interval guarantees.
"""

from dataclasses import dataclass
from decimal import Decimal as D
from typing import NamedTuple

Vector = tuple[D, ...]
Table = tuple[Vector, ...]
ONE = D(1)
ZERO = D(0)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), ZERO)


def distribution(row, *, positive=False):
    if (
        not row
        or any(not x.is_finite() or x < 0 or (positive and not x) for x in row)
        or sum(row) != ONE
    ):
        raise ValueError("expected probability vector on the stated support")


def normalize(weights):
    total = sum(weights)
    return tuple(w / total for w in weights)


class Response(NamedTuple):
    value: D
    policy: Vector
    slope: Vector
    denominators: Vector

    def curvature(self, h):
        """Second derivative for maximization. Negate for minimization."""
        mean = dot(self.slope, h)
        terms = ((x - mean) ** 2 / z for x, z in zip(h, self.denominators, strict=True))
        return 2 * dot(self.slope, terms)


def posterior(prior, penalty, scores):
    """Solve for the distance from the largest score to the normalizer."""
    distribution(prior, positive=True)
    if not penalty.is_finite() or penalty <= 0:
        raise ValueError("expected a positive penalty")
    if len(prior) != len(scores) or any(not q.is_finite() for q in scores):
        raise ValueError("expected a finite score per action")
    top = max(scores)
    gaps = tuple(top - q for q in scores)
    lo = sum(p for p, gap in zip(prior, gaps, strict=True) if not gap) * penalty
    hi = penalty
    weights = tuple(p * penalty for p in prior)
    while lo < hi:
        # A geometric step avoids walking down every power of two for tiny priors.
        mid = (lo * hi).sqrt() if hi > 2 * lo else (lo + hi) / 2
        if mid <= lo or mid >= hi:
            break
        mass = sum(w / (mid + g) for w, g in zip(weights, gaps, strict=True))
        if mass > 1:
            lo = mid
        elif mass < 1:
            hi = mid
        else:
            lo = hi = mid
    root = (lo + hi) / 2
    denom = tuple(root + g for g in gaps)
    policy = normalize(tuple(w / z for w, z in zip(weights, denom, strict=True)))
    slope = normalize(tuple(p / z for p, z in zip(policy, denom, strict=True)))
    return Response(top + (root - penalty), policy, slope, denom)


def minimum_span(a, b, penalty, change):
    """Return the greatest lower bound on span for this change and the initial mass."""
    if min(a, b, penalty) <= 0 or a + b > 1 or not 0 <= change < 1:
        raise ValueError("invalid prior masses, price or tolerance")
    if a > b:
        span, start = minimum_span(b, a, penalty, change)
        return span, (ONE - change) - start
    lo, hi = ZERO, (ONE - change) / 2
    while lo < hi:
        x = (lo + hi) / 2
        if not lo < x < hi:
            break
        # Avoid subtracting nearly equal numbers near an endpoint.
        z = (ONE - change) - x
        left = a * (2 * x + change) * (z * (z + change)) ** 2
        right = b * (2 * z + change) * (x * (x + change)) ** 2
        if left == right:
            lo = hi = x
            break
        if left > right:
            lo = x
        else:
            hi = x
    x = (lo + hi) / 2
    z = (ONE - change) - x
    return penalty * change * (a / (x * (x + change)) + b / (z * (z + change))), x


@dataclass(frozen=True)
class Row:
    prior: Vector
    penalty: D
    rewards: Vector
    transition: Table
    sense: int = 1

    def __post_init__(self):
        distribution(self.prior, positive=True)
        if (
            self.sense not in (-1, 1)
            or not self.penalty.is_finite()
            or self.penalty <= 0
        ):
            raise ValueError("invalid sense or penalty")
        if len(self.prior) != len(self.rewards) or len(self.prior) != len(
            self.transition
        ):
            raise ValueError("expected reward and transition per action")
        for p in self.transition:
            distribution(p)
            if len(p) != len(self.transition[0]):
                raise ValueError("inconsistent successor shape")

    def coefficient(self):
        if len(self.prior) == 1:
            return ZERO
        a, b = sorted(self.prior)[:2]
        return ONE / (self.penalty * (a * b).sqrt())

    def at(self, continuation):
        q = tuple(
            self.sense * (r + dot(p, continuation))
            for r, p in zip(self.rewards, self.transition, strict=True)
        )
        result = posterior(self.prior, self.penalty, q)
        return result._replace(value=self.sense * result.value)


def exact(layers, terminal):
    """Scalar backward induction. Each state reads the solved next layer."""
    out = [terminal]
    for layer in reversed(layers):
        out.append(tuple(row.at(out[-1]).value for row in layer))
    return tuple(reversed(out))


def tilt(weights, values, scale):
    """Log mean divided by scale, and its derivative with respect to values."""
    if not scale:
        return dot(weights, values), weights
    shift = (max if scale > 0 else min)(
        v for w, v in zip(weights, values, strict=True) if w
    )
    mass = tuple(
        w * ((v - shift) * scale).exp() if w else ZERO
        for w, v in zip(weights, values, strict=True)
    )
    return shift + sum(mass).ln() / scale, normalize(mass)


class Bounds(NamedTuple):
    tangent: Table
    lower: Table
    upper: Table


def envelope(row, slope, center, child, sign, coefficient):
    """One comparison channel, excluding the current residual."""
    scale = sign * row.coefficient() if row.sense == sign else ZERO
    offsets = tuple(dot(p, center) for p in row.transition)
    adjust, policy = tilt(slope, offsets, scale)
    law = tuple(dot(policy, col) for col in zip(*row.transition, strict=True))
    values = tuple(x - a for x, a in zip(child, center, strict=True))
    tail, _ = tilt(law, values, sign * coefficient)
    return adjust + tail


def compare(layers, guess, center=None, coefficient=None):
    """Solve the affine and two exponential comparisons at a single guess."""
    shape = tuple(map(len, layers))
    if tuple(map(len, guess[:-1])) != shape or not guess:
        raise ValueError("one guess per state, followed by terminal payoffs")
    if center is None:
        center = tuple((ZERO,) * len(v) for v in guess)
    if tuple(map(len, center)) != tuple(map(len, guess)) or any(center[-1]):
        raise ValueError("center must match the model and vanish at terminals")
    limit = max((row.coefficient() for layer in layers for row in layer), default=ZERO)
    if coefficient is None:
        coefficient = limit
    if coefficient < limit:
        raise ValueError("common coefficient too small")
    all_max = all(row.sense == 1 for layer in layers for row in layer)
    all_min = all(row.sense == -1 for layer in layers for row in layer)
    current = [(ZERO, ZERO, ZERO)] * len(guess[-1])
    out = [current]
    # Fix the slope at the guess. Store log(W)/scale to avoid raising e to a long path sum.
    for t in reversed(range(len(layers))):
        work = []
        linear, negative, positive = zip(*current, strict=True)
        for i, row in enumerate(layers[t]):
            answer = row.at(guess[t + 1])
            d = answer.value - guess[t][i]
            tangent = d + dot(answer.slope, (dot(p, linear) for p in row.transition))
            lower = upper = tangent
            if not all_max and coefficient:
                lower = d + envelope(
                    row, answer.slope, center[t + 1], negative, -1, coefficient
                )
            if not all_min and coefficient:
                upper = d + envelope(
                    row, answer.slope, center[t + 1], positive, 1, coefficient
                )
            work.append((tangent, lower, upper))
        current = work
        out.append(work)
    corrections = list(reversed(out))
    return Bounds(
        *(
            tuple(
                tuple(x + entry[channel] for x, entry in zip(v, step, strict=True))
                for v, step in zip(guess, corrections, strict=True)
            )
            for channel in range(3)
        )
    )
