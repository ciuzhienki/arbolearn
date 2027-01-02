"""Exact conditional anchor on a small paid set via alternating subset sums."""

from fractions import Fraction as F


def _sums(items):
    totals = [0]
    for value in items:
        totals += [x + value for x in totals]
    return totals


def _difference(values, *, upper=False):
    """Take alternating sums over contained sets or containing sets."""
    out = list(values)
    bit = 1
    while bit < len(out):
        for start in range(0, len(out), 2 * bit):
            for i in range(start, start + bit):
                j = i + bit
                out[i if upper else j] = out[j] - out[i]
        bit *= 2
    return out


def condition(prior, low, high, k, answers):
    """Return rational masses given exactly the union of the k independent lists.

    Supply every positive integer prior, including those of unpaid actions. The keys of answers are the paid set. Each value is the integer multiplier before multiplying by the prior. The exponential reference accepts up to twelve paid actions.
    """
    prior = tuple(prior)
    if not prior or any(type(p) is not int or p <= 0 for p in prior):
        raise ValueError("expected positive integer priors")
    if type(low) is not int or type(high) is not int or not 0 < low < high:
        raise ValueError("expected strict positive integer multiplier bounds")
    if type(k) is not int or k < 2:
        raise ValueError("expected at least two independent lists")
    labels = tuple(answers)
    if not 1 <= len(labels) <= 12:
        raise ValueError("expected one to twelve paid actions")
    if any(type(i) is not int or not 0 <= i < len(prior) for i in labels):
        raise ValueError("invalid paid label")
    factors = [answers[i] for i in labels]
    if any(type(m) is not int or not low <= m <= high for m in factors):
        raise ValueError("invalid multiplier")

    # Keep prior and weighted masses on their original integer scales.
    total = sum(prior)
    p = [prior[i] for i in labels]
    w = [a * m for a, m in zip(p, factors, strict=True)]
    b, a = _sums(p), _sums(w)
    d = [total - v for v in b]
    subsets = range(len(b))
    g = [low * b[t] + high * d[t] for t in subsets]
    rho = [F(low * b[t], g[t]) for t in subsets]
    f = [F(low * total, g[t] * (a[t] + high * d[t])) for t in subsets]
    pilot = _difference(r ** (k - 1) for r in rho)
    observed = _difference(r**k for r in rho)[-1]
    cover = _difference(rho, upper=True)
    first = _difference(f, upper=True)
    second = _difference((d[t] * f[t] for t in subsets), upper=True)

    out = [F(0)] * len(labels)
    for h in range(1, len(pilot)):
        # The held list must supply every missing label, and may repeat any pilot label.
        rest = cover[h]
        for j, m in enumerate(factors):
            bit = 1 << j
            if not h & bit:
                base = h | bit
                scale = F(high - m, a[h] + d[h] * m)
                mass = w[j] * (first[base] + scale * second[base])
                if mass < 0:
                    raise ArithmeticError("negative outside mass")
                out[j] += pilot[h] * mass
                rest -= mass
        if rest < 0:
            raise ArithmeticError("negative pilot mass")
        unit = pilot[h] * rest / a[h]
        for j, weight in enumerate(w):
            if h & (1 << j):
                out[j] += weight * unit
    if observed <= 0 or sum(out) != observed or min(out) < 0:
        raise ArithmeticError("invalid conditional law")
    return {i: v / observed for i, v in zip(labels, out, strict=True)}
