"""Independent endpoint reference using exact fractions and source permutations."""

from bisect import bisect_right
from fractions import Fraction as F
from functools import cache
from itertools import permutations
from math import lcm

from catalog import DESIGNS
from geometry import COSTS, TICKS, VALUE, VARIANTS, D, Q


@cache
def boundaries(tilt, residual):
    # Prefix sums from individual masses, independent of the inverse polynomial.
    edge = [0]
    for j in range(Q):
        z = 2 * j + 1 - Q
        if residual:
            w = 16 * max(z if tilt > 0 else -z, 0)
        else:
            w = 4 * Q + tilt * z
        edge.append(edge[-1] + w)
    if edge[-1] != D:
        raise ArithmeticError("invalid kernel")
    return edge


def rank_words(words):
    ranks = tuple(x % D for x in words[:4])
    events = tuple(x % D for x in words[4:])
    common = ranks[:2] * 2
    shared = events[:2] * 2
    one = events[:1] * 4

    def strat(u):
        return tuple((x + (j % 2) * D) // 2 for j, x in enumerate(u))

    stacked = strat(common)
    mirror = stacked[:2] + tuple(D - 1 - x for x in stacked[:2])
    system = (events[0], (events[0] + D // 2) % D) * 2
    return {
        "I": (ranks, events),
        "G": (ranks, one),
        "S": (strat(ranks), events),
        "SG": (strat(ranks), one),
        "C": (common, shared),
        "SC": (stacked, shared),
        "Systematic": (strat(ranks[:1] * 4), system),
        "RI": (ranks, events),
        "RS": (strat(ranks), events),
        "RC": (common, shared),
        "RSC": (stacked, shared),
        "Mirror": (mirror, shared),
    }


def response(j, direction, edge, shock):
    # In oriented coordinates, use the interval that reaches the gate and hinge costs.
    z = direction * (2 * j + 1 - Q)
    left = (28 if edge else -1) * Q // 32
    g = int(left <= z < left + Q // 16)
    cost = sum(max(0, abs(z - Q // 2) - t * (Q // 32)) for t in range(1, 25))
    impulse = F(1 + 4 * g, 4) * (F(1, 8) - int(8 * shock < D))
    return -cost - 2 * VALUE * g, int(impulse * VALUE)


def masses(j, tilt, strat):
    out = []
    for ell in (tilt, -tilt):
        lo, hi = boundaries(ell, False)[j : j + 2]
        for left in (0, D // 2):
            out.append(
                max(0, min(hi, left + D // 2) - max(lo, left)) if strat else hi - lo
            )
    return out


def assigned(rows, pair=False):
    total = 0
    signs = [0] * 4
    for slots in permutations(range(4)):
        if pair and any((i - j) % 2 for i, j in enumerate(slots)):
            continue
        p = 1
        for k, slot in enumerate(slots):
            p *= rows[k][slot]
        total += p
        for k, slot in enumerate(slots):
            signs[k] += p if slot < 2 else -p
    return tuple(F(a, 2 * total) for a in signs)


def coefficients(plan, bins, tilt):
    signs = (F(1, 2), F(1, 2), F(-1, 2), F(-1, 2))
    if "Residual" in DESIGNS[plan]:
        return {"Residual": tuple(x * tilt / 8 for x in signs)}
    w = {"Direct": signs}
    if "All" not in DESIGNS[plan]:
        return w

    strat = plan in ("S", "SG")
    scores = [masses(k, tilt, strat) for k in bins]
    w["All"] = assigned(scores)
    delta = tuple(F(tilt * (2 * j + 1 - Q), 4 * Q) for j in bins)
    for name in ("Zero", "Forecast", "Mid"):
        w[name] = tuple(x / 2 for x in delta)
    if strat:
        return w
    w["Pair"] = assigned(scores, True)
    r = F(tilt**2 * (Q**2 - 1), 48 * Q**2)
    estimate = sum(x * x for x in delta) / 4
    avg = sum(delta) / 4
    for key, moment in (("T", r), ("U", estimate)):
        w[key] = tuple(2 * (x - avg) / (3 + moment) for x in delta)
    w["Row"] = tuple((1 + x) / (4 + 4 * avg) - (1 - x) / (4 - 4 * avg) for x in delta)
    shared = tuple(1 - x * x for x in delta)
    w["Overlap"] = tuple(
        (x - sum(delta) * a / sum(shared)) / 2
        for x, a in zip(delta, shared, strict=True)
    )
    if plan == "I":

        def pilot(i):
            z = [-(delta[i] + delta[i + 2]) / 2] * 4
            z[i], z[i + 2] = delta[i], delta[i + 2]
            return tuple(z)

        w["Pilot"] = pilot(1)
        w["Cross"] = tuple((u + v) / 2 for u, v in zip(pilot(0), pilot(1), strict=True))
    return w


def project(weights, path, name):
    # Lift each linear map to one common denominator. This also covers tied costs.
    factor = lcm(*(a.denominator for a in weights))
    ints = tuple(int(a * factor) for a in weights)
    base = sum(a * r[0] for a, r in zip(ints, path, strict=True))
    noise = sum(a * r[1] for a, r in zip(ints, path, strict=True))
    den = factor * VALUE
    for sigma, p, e in VARIANTS:
        offset = (2 * p + e) * VALUE // 2
        if name in ("Forecast", "Mid"):
            offset -= p * VALUE - (name == "Mid") * (VALUE // 2)
        raw = base + noise * sigma + sum(ints) * offset
        tick = -((-raw * TICKS) // den)
        if any((tick > c * (TICKS // 8)) != (8 * raw > c * den) for c in COSTS):
            raise ArithmeticError("misclassified tick")
        yield tick


def oracle(scene, words):
    b, tilt, edge = scene
    entries = []
    for plan, (ranks, shocks) in rank_words(words).items():
        residual = "Residual" in DESIGNS[plan]
        bins = tuple(
            bisect_right(boundaries(tilt if i < 2 else -tilt, residual), rank) - 1
            for i, rank in enumerate(ranks)
        )
        path = tuple(response(j, b, edge, s) for j, s in zip(bins, shocks, strict=True))
        weights = coefficients(plan, bins, tilt)
        for name in DESIGNS[plan]:
            entries.append(tuple(project(weights[name], path, name)))
    yield from zip(*entries, strict=True)
