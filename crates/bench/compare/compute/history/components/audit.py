"""Reconstruct signed observations and use a second representation of both estimates."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import exp, fsum, log, log2

import components as c


def observations(pop, b, truth):
    rows = Counter()
    for i, j in product(range(3), repeat=2):
        for s, u, a, d in product((-1, 1), repeat=4):
            r = b * u + truth * s * pop.x[i] + pop.noise * a
            t = b * u + truth * s * pop.x[j] + pop.noise * d
            rows[i, j, s, r, t] += pop.masses[i] * pop.masses[j]
    return rows


def evidence(pop, b, truth):
    actual = observations(pop, b, truth)
    other = observations(pop, b, -truth)
    terms, beliefs = Counter(), Counter()
    for key, w in actual.items():
        i, j, s, r, t = key
        x, y = s * pop.x[i], s * pop.x[j]
        prior = F(pop.masses[i], sum(pop.masses))
        v = (r - t) ** 2 / (4 * prior) if i == j else F(0)
        d2, dz = (x - y) ** 2, truth * (x - y) * (r - t)
        h, l = 2 * (x**2 + y**2), 2 * truth * (x * r + y * t)
        terms[d2, dz, h, l, v, r * t] += w
        beliefs[F(w - other[key], w + other[key])] += w
    return terms, beliefs


def normalized(terms):
    result = Counter()
    for (d, z, h, l, v, t), mass in terms.items():
        c.require((6 * v).denominator == 1, "moment representation")
        result[d, h - d, z, l - z, int(6 * v), 6 * t] += mass
    return result


def histories(terms, beliefs):
    # Combine direct and free-intercept regressions with exact rational weights.
    paths = [(F(2), F(0), F(1, 2), F(1, 2), 1)]
    posterior = Counter({F(0): 1})
    stats = Counter({(0, 0, 0, 0): 1})
    for n in (1, 2, 3):
        slopes, nxt_beliefs, nxt_stats = Counter(), Counter(), Counter()
        successors = []
        for h, l, noise, level, count in paths:
            keep = noise / (noise + max(level, 0))
            for (a, b, direct_h, direct_l, v, t), qty in terms.items():
                den = h + keep * direct_h + (1 - keep) * a
                num = l + keep * direct_l + (1 - keep) * b
                slopes[num / den] += count * qty
                if n != 3:
                    successors.append((den, num, noise + v, level + t, count * qty))
        for prev, count in posterior.items():
            for update, qty in beliefs.items():
                nxt_beliefs[(prev + update) / (1 + prev * update)] += count * qty
        for (d, z, h, l), count in stats.items():
            for (a, b, direct_h, direct_l, _, _), qty in terms.items():
                nxt_stats[d + a, z + b, h + direct_h, l + direct_l] += count * qty
        posterior, stats, paths = nxt_beliefs, nxt_stats, successors
        fixed = Counter({(a, h - a, b, l - b): w for (a, b, h, l), w in stats.items()})
        yield n, fixed, slopes, posterior


@cache
def score(pop, t):
    utility, reward, hit = 0.0, 0.0, 0.0
    prior = [w / sum(pop.masses) for w in pop.masses]
    for s in (1, -1):
        values = [f * s for f in pop.x]
        logs = [
            log(p) + float(t) * x * log(2) for p, x in zip(prior, values, strict=True)
        ]
        weights = [exp(l - max(logs)) for l in logs]
        probs = [u / sum(weights) for u in weights]
        gain = sum(x * a for x, a in zip(values, probs, strict=True))
        penalty = sum(a * log2(a / p) for a, p in zip(probs, prior, strict=True))
        utility += (gain - penalty) / 2
        reward += gain / 2
        modes = [x for x, l in zip(values, logs, strict=True) if max(logs) - l < 1e-12]
        hit += (max(values) in modes) / (2 * len(modes))
    return utility, reward, hit, float((t - 1) ** 2)


def equal(values, reference):
    for a, b in zip(values, reference, strict=True):
        c.require(abs(a - b) < 1e-10, "real-valued check")


def policies(pop, b, increments, odds):
    pos, obs = evidence(pop, b, 1)
    neg, opposite = evidence(pop, b, -1)
    c.require(pos == neg and obs == opposite, "sign symmetry")
    c.require(normalized(pos) == increments, "signed draws")
    main = c.policy_laws(increments, odds)
    for row, reference in zip(main, histories(pos, obs), strict=True):
        c.require(row == reference, "history distributions")
        n, fixed, adaptive, posterior = row
        results = {}
        for method, law in c.estimators(fixed, adaptive, posterior):
            mass = pop.total**n
            c.require(law.total() == mass, "policy mass")
            metrics = c.integrate(pop, law)
            terms = [(w, score(pop, t)) for t, w in law.items()]
            check = [fsum(w * val[j] for w, val in terms) / mass for j in range(4)]
            equal(metrics, check)
            results[method] = metrics
        cap = results["posterior"][0]
        for method, scores in results.items():
            if method != "known":
                c.require(scores[0] <= cap + 1e-10, "posterior bound")
        c.require(cap <= results["known"][0] + 1e-10, "information bound")
        yield n, results
    score.cache_clear()
    c.score.cache_clear()


def diagnostics(pop, b, increments):
    terms, _ = evidence(pop, b, 1)
    updates = Counter()
    # The absolute value of the second coordinate is at most 3 + 16 × 6 × 7².
    for (*_, v, t), mass in terms.items():
        updates[(int(v * 6) << 16) + 6 * t] += mass
    encoded = Counter({(3 << 16) + 3: 1})
    step = 0
    for m, dist in c.moments(increments):
        while step < m:
            nxt = Counter()
            for dv, w in updates.items():
                for state, count in encoded.items():
                    nxt[state + dv] += count * w
            step += 1
            encoded = nxt
        total = pop.total**m
        c.require(dist.total() == total, "moment mass")
        c.require(
            {(v << 16) + t: w for (v, t), w in dist.items()} == encoded, "moments"
        )
        actual = c.diagnostic(pop, b, dist)
        risk = local(pop, terms)
        hist = fsum(w * risk(v / (v + max(t, 0))) for (v, t), w in dist.items()) / total
        fixed = pop.noise**2 / (pop.noise**2 + pop.offset**2)
        oracle = pop.noise**2 / (pop.noise**2 + 2 * b**2)
        equal(actual, (hist, risk(0.5), risk(fixed), risk(oracle)))
        yield m, actual


def local(pop, terms):
    # Measure curvature and squared error of each channel directly at θ = +1.
    a = b = aa = ab = bb = 0
    for (d, z, h, l, _, _), count in terms.items():
        x, y = z - d, (l - h) - (z - d)
        a += d * count
        b += (h - d) * count
        aa += x * x * count
        ab += x * y * count
        bb += y * y * count
    return lambda w: pop.total * (aa + 2 * ab * w + bb * w**2) / (a + b * w) ** 2
