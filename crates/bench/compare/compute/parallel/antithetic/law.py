"""Exact laws of paired decisions on small sign models."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import lcm
from typing import NamedTuple

CASES = tuple(product(("Linear", "Scale", "Clip"), (2, 3))) + (
    ("Even", 2),
    ("Reverse", 1),
)


class Trace(NamedTuple):
    states: tuple
    value: F


def rollout(kind, a, signs):
    """Return one state per transition and the final discounted gain."""
    if kind == "Even":
        u, v = signs
        return Trace((0, (a, a * u)), F(a - (a * u + a * v) ** 2))
    if kind == "Reverse":
        (z,) = signs
        return Trace((0,), F(1, 4) + z if a else F(-z))
    x, gain, discount = F(1), F(0), F(1)
    states = []
    for t, z in enumerate(signs):
        states.append(x)
        u = -a if t == 0 else -x / 2
        gain -= discount * (x * x + F(u * u, 4))
        discount *= F(7, 8)
        m = 3 * x / 4 + u
        x = m + F(z, 2) * (1 + m / 2 if kind == "Scale" else 1)
        if kind == "Clip":
            x = max(F(-1), min(F(1), x))
    return Trace(tuple(states), gain - discount * x * x)


def negate(z):
    return tuple(-x for x in z)


def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


def combine(a, b, sign=1):
    """Convolve integer multiplicities of independent variables."""
    out = Counter()
    for x, px in a.items():
        for y, py in b.items():
            out[x + sign * y] += px * py
    return out


def average(base, count):
    # Count on a common integer grid to avoid repeated fraction reduction.
    grid = lcm(*(x.denominator for x in base))
    weights = Counter(
        {x.numerator * (grid // x.denominator): k for x, k in base.items()}
    )
    total = weights
    for _ in range(1, count):
        total = combine(total, weights)
    return Counter({F(s, grid * count): p for s, p in total.items()})


def after_meeting(left, right, u, v):
    # Independent until both states coincide under identical feedback.
    for t in range(1, len(u)):
        if left[u].states[t] == right[v].states[t]:
            v = v[:t] + u[t:]
            break
    return right[v].value - left[u].value


def pilot(gaps):
    # Each triple supplies four trajectories per action. The second uses the opposite signs.
    plain, projected = Counter(), Counter()
    for z, v, w in product(gaps, repeat=3):
        pos, neg = gaps[z], gaps[negate(z)]
        total = pos + neg + gaps[v] + gaps[w]
        odd = (pos - neg) / 2
        plain[total / 4] += 1
        projected[(total - odd * (dot(z, v) + dot(z, w)) / len(z)) / 4] += 1
    return plain, projected


def expectation(law):
    return sum(x * k for x, k in law.items()) / law.total()


def variance(law):
    mean = expectation(law)
    return sum((x - mean) ** 2 * k for x, k in law.items()) / law.total()


def laws(left, right):
    """Return exact distributions of the estimated difference for each design."""
    gaps = {u: right[u].value - left[u].value for u in left}
    independent = Counter(right[v].value - left[u].value for u in left for v in right)
    xdd = Counter(after_meeting(left, right, u, v) for u in left for v in right)

    def paired(table):
        return Counter((table[u].value + table[negate(u)].value) / 2 for u in table)

    common = Counter((x + gaps[negate(u)]) / 2 for u, x in gaps.items())
    plain, projected = pilot(gaps)
    return gaps, {
        "Independent": average(independent, 4),
        "XDD": average(xdd, 4),
        "Shared": average(Counter(gaps.values()), 4),
        "SeparatePairs": average(combine(paired(right), paired(left), -1), 2),
        "SharedPairs": average(common, 2),
        "Pilot": plain,
        "Projection": projected,
    }


def components(gaps):
    h = len(next(iter(gaps)))
    odd = Counter((x - gaps[negate(z)]) / 2 for z, x in gaps.items())
    b = [sum(x * z[t] for z, x in gaps.items()) / len(gaps) for t in range(h)]
    v = variance(odd)
    return variance(Counter(gaps.values())) - v, v, dot(b, b)


class Score(NamedTuple):
    bias: F
    variance: F
    ties: F
    errors: F
    regret: F
    regret_one: F
    regret_fair: F


def score(law, target):
    count = law.total()
    ties = F(law[0], count)
    wrong = sum(k for x, k in law.items() if target and (x > 0) != (target > 0))
    probability = F(wrong, count)
    regret = abs(target) * probability
    return Score(
        expectation(law) - target,
        variance(law),
        ties,
        probability,
        regret,
        regret - target * ties,
        regret - target * ties / 2,
    )


def evaluate(kind, h):
    left, right = (
        {z: rollout(kind, a, z) for z in product((-1, 1), repeat=h)} for a in (0, 1)
    )
    target = expectation(Counter(t.value for t in right.values())) - expectation(
        Counter(t.value for t in left.values())
    )
    gaps, designs = laws(left, right)
    zero = [rollout(kind, a, (0,) * h) for a in (0, 1)]
    designs["MeanModel"] = Counter({zero[1].value - zero[0].value: 1})
    paid = sum(
        len(t.states)
        for series in (left.values(), right.values(), zero)
        for t in series
    )
    return (
        target,
        components(gaps),
        {m: score(dist, target) for m, dist in designs.items()},
        paid,
    )
