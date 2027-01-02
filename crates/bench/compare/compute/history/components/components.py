"""Exact history weights for one update with two action samples per state."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations_with_replacement, product
from math import fsum, log2
from typing import NamedTuple


class Population(NamedTuple):
    name: str
    x: tuple
    masses: tuple
    noise: int
    offset: int

    @property
    def action_mass(self):
        return sum(self.masses)

    @property
    def total(self):
        # Two orientations, two offsets, four noise pairs, and two independent actions.
        return 16 * self.action_mass**2


SOURCE = Population("source", (-1, 0, 2), (2, 1, 1), 1, 2)
SHIFT = Population("shift", (-2, 1, 2), (3, 4, 1), 2, 3)
RHO = (F(0), F(1, 9), F(2, 11), F(1, 5), F(4, 13), F(1, 2), F(1))
GRID = tuple(product(RHO, (F(0), F(1, 2), F(1), F(2))))
STEPS = (0, 1, 2, 4, 8, 16)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def draws(pop, b):
    """Reflect to a positive slope and feature orientation, then group unordered pairs."""
    increments, odds = Counter(), Counter()
    for i, j in combinations_with_replacement(range(3), 2):
        x, y = pop.x[i], pop.x[j]
        m, d = x + y, x - y
        weight = pop.masses[i] * pop.masses[j] * (2 if i == j else 4)
        observed = Counter()
        for u, a, c in product((-1, 1), repeat=3):
            r, t = b * u + x + a * pop.noise, b * u + y + c * pop.noise
            observed[r, t] += weight
            # Four times the normal equations. The last two entries are six times the moments.
            v = (
                F(3 * (r - t) ** 2 * pop.action_mass, 2 * pop.masses[i])
                if i == j
                else F(0)
            )
            require(v.denominator == 1, "moment units")
            increments[d * d, m * m, d * (r - t), m * (r + t), int(v), 6 * r * t] += (
                weight
            )
        for (r, t), count in observed.items():
            odds[F(observed[-r, -t], count)] += count
    require(increments.total() == odds.total() == pop.total, "draw mass")
    return increments, odds


def policy_laws(increments, odds):
    """Update each row with its own past. Aggregate fixed statistics separately."""
    fixed = Counter({(0, 0, 0, 0): 1})
    ratios = Counter({F(1): 1})
    paths = [(0, 0, 1, 3, 3, 1)]
    for n in range(1, 4):
        next_fixed, next_ratios, history = Counter(), Counter(), Counter()
        for (a, b, c, d), mass in fixed.items():
            for (i, j, k, l, _, _), w in increments.items():
                next_fixed[a + i, b + j, c + k, d + l] += mass * w
        for old, mass in ratios.items():
            for factor, w in odds.items():
                next_ratios[old * factor] += mass * w
        children = []
        for lhs, rhs, scale, v, t, mass in paths:
            denom = v + max(t, 0)
            unit = scale * denom
            for (a, b, c, d, dv, dt), w in increments.items():
                h = lhs * denom + (a * denom + v * b) * scale
                l = rhs * denom + (c * denom + v * d) * scale
                history[F(l, h + 2 * unit)] += mass * w
                if n < 3:
                    children.append((h, l, unit, v + dv, t + dt, mass * w))
        fixed, ratios, paths = next_fixed, next_ratios, children
        posterior = Counter({(1 - r) / (1 + r): w for r, w in ratios.items()})
        yield n, fixed, history, posterior


def estimators(fixed, adaptive, posterior):
    mass = fixed.total()
    yield "prior", Counter({F(0): mass})
    yield "known", Counter({F(1): mass})
    yield "posterior", posterior
    yield "history", adaptive
    for weight, ridge in GRID:
        i, j = weight.as_integer_ratio()
        regularizer = int(4 * ridge) * j
        law = Counter()
        for (a, b, c, d), count in fixed.items():
            h = a * j + i * b + regularizer
            law[F(c * j + i * d, h or 1)] += count
        yield f"{weight}+{ridge}", law


def equal_logits(top, other, slope, masses, features):
    # A rational exponent can yield a rational power of two only at an integer.
    gap = slope * (features[top] - features[other])
    if gap.denominator != 1:
        return False
    k = int(gap)
    return masses[top] << max(k, 0) == masses[other] << max(-k, 0)


@cache
def score(pop, slope):
    """Compute the regularized reward from the log partition."""
    t = float(slope)
    utility = reward = hit = 0.0
    for sign in (-1, 1):
        x = tuple(sign * f for f in pop.x)
        weights = [p * 2 ** (t * a) for p, a in zip(pop.masses, x, strict=True)]
        z = fsum(weights)
        gain = fsum(w * a for w, a in zip(weights, x, strict=True)) / z
        reward += gain / 2
        utility += ((1 - t) * gain + log2(z / pop.action_mass)) / 2
        top = weights.index(max(weights))
        modes = [i for i in range(3) if equal_logits(top, i, slope, pop.masses, x)]
        hit += (x.index(max(x)) in modes) / (2 * len(modes))
    return utility, reward, hit, (t - 1) ** 2


def integrate(pop, law):
    mass = law.total()
    terms = [(score(pop, t), count / mass) for t, count in law.items()]
    return tuple(fsum(w * result[i] for result, w in terms) for i in range(4))


def moments(increments):
    signals = Counter()
    for (*_, v, t), w in increments.items():
        signals[v, t] += w
    dist = Counter({(3, 3): 1})
    yield 0, dist
    for m in range(1, max(STEPS) + 1):
        nxt = Counter()
        for (v, t), count in dist.items():
            for (dv, dt), w in signals.items():
                nxt[v + dv, t + dt] += count * w
        dist = nxt
        if m in STEPS:
            yield m, dist


def diagnostic(pop, b, dist):
    feature = (
        sum(a * x * x for a, x in zip(pop.masses, pop.x, strict=True)) / pop.action_mass
    )
    noise = pop.noise**2 / 2

    def risk(weight):
        return 2 * (noise + (noise + b * b) * weight**2) / (feature * (1 + weight) ** 2)

    fixed = noise / (noise + pop.offset**2 / 2)
    oracle = noise / (noise + b**2)
    total = dist.total()
    past = fsum(w * risk(v / (v + max(0, t))) for (v, t), w in dist.items()) / total
    return past, risk(0.5), risk(fixed), risk(oracle)
