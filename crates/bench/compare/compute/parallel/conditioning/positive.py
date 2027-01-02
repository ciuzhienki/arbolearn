"""Integrate out the entire ticket history given the paid actions.

Every recurrence uses nonnegative terms. The state space is exponential in the number of distinct replies. Use only as a reference for small sets.
"""

from fractions import Fraction
from operator import truediv


def bits(mask):
    original = mask
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1, original ^ bit
        mask ^= bit


def condition(prior, low, high, k, answers, *, rational=False):
    """Return the conditional anchor law on the given nonempty paid set."""
    if any(type(p) is not int or p <= 0 for p in prior):
        raise ValueError("positive integer weights required")
    if not all(type(n) is int for n in (low, high, k)) or not (
        0 < low < high and k >= 2
    ):
        raise ValueError("strict positive bounds and independent lists required")
    if not 1 <= len(answers) <= 12:
        raise ValueError("the subset reference requires one to twelve paid actions")
    for j, m in answers.items():
        if (
            type(j) is not int
            or not 0 <= j < len(prior)
            or type(m) is not int
            or not low <= m <= high
        ):
            raise ValueError("invalid paid action or multiplier")
    ids = sorted(answers)
    pri = [prior[i] for i in ids]
    mult = [answers[i] for i in ids]
    ratio = Fraction if rational else truediv
    total = sum(prior)
    size = 1 << len(ids)
    full = size - 1
    choices = list(range(size))
    nu = ratio(high - low, high)
    s = ratio(low, high)
    x = [ratio(m, high) for m in mult]
    rem = [ratio(high - m, high) for m in mult]
    lift = [ratio(m - low, high) for m in mult]
    p = [ratio(z, total) for z in pri]
    mass = [0] * size
    observed = [0] * size
    for h in choices[1:]:
        i, rest = next(bits(h))
        mass[h] = mass[rest] + pri[i]
        observed[h] = observed[rest] + pri[i] * mult[i]
    b = [ratio(w, total) for w in mass]
    a = [ratio(w, total * high) for w in observed]
    g = [ratio((total - w) * high + w * low, total * high) for w in mass]
    gap = [ratio(observed[h] - mass[h] * low, total * high) for h in choices]
    # Extract a scale per label before taking any products of probabilities.
    scale = g[full]
    t = [g[full ^ (1 << i)] for i in range(len(ids))]

    def add_list(prev):
        out = [0] * size
        for h in choices[1:]:
            parent = sum(t[i] * (scale * prev[r] + nu * out[r]) for i, r in bits(h))
            out[h] = (scale * b[h] * prev[h] + parent) / g[h]
        return out

    z = [1] + [0] * (size - 1)
    for _ in range(k - 1):
        z = add_list(z)
    probability = add_list(z)[full]

    # Sum over ways to complete a partial set. Edges add a missing label.
    u, v, w, j = ([0] * size for _ in range(4))
    for h in reversed(choices[1:]):
        source = int(h == full)
        su = sv = sw = sj = 0
        for i, comp in bits(full ^ h):
            child = full ^ comp
            su += t[i] * u[child]
            sv += t[i] * rem[i] * v[child]
            sw += t[i] * rem[i] * w[child]
            sj += t[i] * w[child]
        u[h] = (source + nu * su) / g[h]
        v[h] = (source + sv) / (g[h] + gap[h])
        w[h] = (u[h] + sw) / (g[h] + gap[h])
        j[h] = sj

    weights = [0] * len(ids)
    for h in choices[1:]:
        pilot = z[h] * b[h] if h == full else 0
        for i, comp in bits(full ^ h):
            child = full ^ comp
            flow = v[child] + gap[h] * w[child] + lift[i] * (p[i] * w[child] + j[child])
            weight = z[h] * scale * t[i] * flow / g[h]
            outside = g[h] * x[i]
            inside = gap[h] + s * b[h] * rem[i]
            weights[i] += weight * (outside / (outside + inside))
            pilot += weight * (inside / (outside + inside))
        for i, _ in bits(h):
            weights[i] += pilot * (p[i] * x[i] / a[h])
    norm = sum(weights)
    if not (norm > 0 and probability > 0 and min(weights) >= 0):
        raise ArithmeticError("invalid set probability")
    if rational:
        if probability != norm:
            raise ArithmeticError("inconsistent total flow")
    elif not abs(norm / probability - 1) < 1e-11:
        raise ArithmeticError("set probability drift")
    return {i: wt / norm for i, wt in zip(ids, weights, strict=True)}
