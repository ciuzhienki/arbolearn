"""Exact counts for a binary shared slope observed through two noisy actions per state."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb, fsum, log2

PRIORS = (F(1, 2), F(7, 8))
OFFSETS = (0, 1, 3)
LENGTHS = (1, 4, 8)
SCALES = (1, 2)
GRID = tuple(product((F(0), F(1, 10), F(1, 2), F(1)), (0, 1)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def masses(prior):
    p, q = prior.numerator, prior.denominator
    return 2 * p * (q - p), p * p + (q - p) ** 2


def total(prior, n):
    # Two action choices, one orientation, one offset sign, and four noise signs per pair.
    return (64 * prior.denominator**2) ** n


def counts(prior, b, n):
    """Condition on K distinct pairs. Reflect all rewards to the positive true slope."""
    distinct, same = masses(prior)
    tally = Counter()
    for k in range(n + 1):
        m = n - k
        factor = comb(n, k) * distinct**k * same**m * 2 ** (n + k)
        terms = Counter()
        for v, t in product(range(4 * m + 1), range(m + 1)):
            terms[v - m + b * (2 * t - m)] += comb(4 * m, v) * comb(m, t)
        for u in range(4 * k + 1):
            mult = factor * comb(4 * k, u)
            for c, qty in terms.items():
                tally[k, u - k, c] = mult * qty
    require(tally.total() == total(prior, n), "count normalization")
    return tally


def likelihood(b, second, slope):
    """Fix the first feature at +1 by joint sign symmetry. Keep both raw rewards."""
    outcomes = Counter()
    for shift, u, v in product((-b, b), range(3), range(3)):
        first = slope + shift + 2 * u - 2
        other = second * slope + shift + 2 * v - 2
        outcomes[first, other] += comb(2, u) * comb(2, v)
    return outcomes


def odds(prior, b):
    # Likelihood of the opposite sign divided by the likelihood of the true sign.
    result = Counter()
    for action, mass in zip((-1, 1), masses(prior), strict=True):
        true = likelihood(b, action, 1)
        other = likelihood(b, action, -1)
        for observation, count in true.items():
            result[F(other[observation], count)] += 2 * mass * count
    require(result.total() == total(prior, 1), "odds normalization")
    return result


def posterior(prior, b, n):
    step = odds(prior, b)
    history = Counter({F(1): 1})
    for _ in range(n):
        nxt = Counter()
        for left, a in history.items():
            for right, c in step.items():
                nxt[left * right] += a * c
        history = nxt
    require(history.total() == total(prior, n), "posterior normalization")
    return Counter({(1 - r) / (1 + r): w for r, w in history.items()})


def fit(k, a, c, n, weight, ridge):
    denom = k + weight * (n - k) + ridge
    return (a + weight * c) / denom if denom else F(0)


def estimators(prior, b, n):
    data = counts(prior, b, n)
    mass = data.total()
    yield "prior", Counter({F(0): mass})
    for weight, ridge in GRID:
        dist = Counter()
        for (k, a, c), w in data.items():
            dist[fit(k, a, c, n, weight, ridge)] += w
        yield f"{weight}+{ridge}", dist
    yield "posterior", posterior(prior, b, n)
    yield "known", Counter({F(1): mass})


@cache
def conditional(prior, scale, t):
    """Conditional metrics for a fitted slope aligned to the positive truth."""
    x = scale * float(t)
    a = 2.0**x
    gain = utility = mode = 0.0
    for p in (float(prior), float(1 - prior)):
        pos, neg = p * a, (1 - p) / a
        reward = scale * (pos - neg) / (pos + neg)
        gain += reward / 2
        utility += ((1 - float(t)) * reward + log2(pos + neg)) / 2
        mode += ((pos > neg) + 0.5 * (pos == neg)) / 2
    return utility, gain, mode, float((1 - t) ** 2)


def evaluate(prior, scale, law):
    mass = law.total()
    terms = [(conditional(prior, scale, t), w / mass) for t, w in law.items()]
    return tuple(fsum(w * m[i] for m, w in terms) for i in range(4))
