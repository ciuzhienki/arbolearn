"""Independent path from signed draws to the policy and its direct KL penalty."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import exp, fsum, log, log2

import contrast as engine


def observations(prior, b, truth):
    outcomes = Counter()
    p = prior.numerator
    masses = (p, prior.denominator - p)
    for i, j in product(range(2), repeat=2):
        for s, z, a, c, d, e in product((-1, 1), repeat=6):
            x, y = s * (1 - 2 * i), s * (1 - 2 * j)
            r, t = truth * x + b * z + a + c, truth * y + b * z + d + e
            outcomes[x, y, r, t] += masses[i] * masses[j]
    return outcomes


def event(observed, truth):
    x, y, r, t = observed
    if x == y:
        return 0, 0, truth * x * (r + t) // 2
    return 1, truth * x * (r - t) // 2, 0


def histories(prior, b, truth, lengths):
    data = observations(prior, b, truth)
    opposite = observations(prior, b, -truth)
    frequencies, likelihoods, evidence = Counter(), Counter(), Counter()
    for row, w in data.items():
        u = opposite[row]
        frequencies[event(row, truth)] += w
        likelihoods[F(u, w)] += w
        evidence[F(w - u, w + u)] += w
    engine.require(likelihoods == engine.odds(prior, b), "pair likelihoods")
    hist, beliefs = Counter({(0, 0, 0): 1}), Counter({F(0): 1})
    for n in range(1, max(lengths) + 1):
        next_hist, next_beliefs = Counter(), Counter()
        for (k, a, c), count in hist.items():
            for (i, j, z), w in frequencies.items():
                next_hist[k + i, a + j, c + z] += w * count
        for prev, count in beliefs.items():
            for datum, w in evidence.items():
                next_beliefs[(prev + datum) / (1 + prev * datum)] += w * count
        hist, beliefs = next_hist, next_beliefs
        if n in lengths:
            engine.require(hist == engine.counts(prior, b, n), "history statistics")
            engine.require(beliefs == engine.posterior(prior, b, n), "posterior")
            yield n, hist, beliefs


def fixed(hist, n, weight, ridge):
    # Solve for a weighted combination of the direct and contrast normal equations.
    direct, pair = weight.numerator, weight.denominator - weight.numerator
    out = Counter()
    for (k, a, c), mass in hist.items():
        rhs = direct * (a + c) + pair * a
        lhs = n * direct + k * pair + ridge * (direct + pair)
        out[F(rhs, lhs or 1)] += mass
    return out


@cache
def direct(prior, h, slope):
    t = float(slope)
    score = gain = hit = 0.0
    for p in (float(prior), float(1 - prior)):
        a = 1 / (1 + (1 - p) / p * exp(-2 * t * h * log(2)))
        reward = (2 * a - 1) * h
        penalty = a * log2(a / p) + (1 - a) * log2((1 - a) / (1 - p))
        score += (reward - penalty) / 2
        gain += reward / 2
        hit += ((a > 0.5) + 0.5 * (a == 0.5)) / 2
    return score, gain, hit, (t - 1) ** 2


def verify(prior, b, lengths, scales, grid):
    cells = {}
    for truth in (-1, 1):
        for n, hist, beliefs in histories(prior, b, truth, lengths):
            mass = hist.total()
            laws = {"prior": Counter({F(0): mass})}
            for weight, ridge in grid:
                laws[f"{weight}+{ridge}"] = fixed(hist, n, weight, ridge)
            laws.update(posterior=beliefs, known=Counter({F(1): mass}))
            engine.require(
                laws == dict(engine.estimators(prior, b, n)), "fitted slopes"
            )
            for h, row in product(scales, laws.items()):
                key, law = row
                direct_terms = [(w, direct(prior, h, t)) for t, w in law.items()]
                scores = engine.evaluate(prior, h, law)
                for i, result in enumerate(scores):
                    ref = fsum(w * val[i] for w, val in direct_terms) / mass
                    engine.require(abs(ref - result) < 1e-10, "policy metrics")
                cells.setdefault((n, h), {})[key] = scores
    return cells
