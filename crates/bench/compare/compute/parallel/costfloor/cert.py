"""Query lower bound for globally unbiased nonnegative probability teachers.

The search uses binary64. Only the independent integer verifier determines the bound. Integer weight vectors are fastest. Floats are interpreted exactly as stored, so round endpoints in the intended direction before calling.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from math import fsum, hypot, isqrt, lcm, nextafter


@dataclass(frozen=True)
class Certificate:
    bits: int
    x: int
    y: tuple[int, ...]


def _problem(weights, lower, budget):
    w, low = tuple(weights), tuple(lower)
    if not w or len(w) != len(low):
        raise ValueError("expected aligned, nonempty weight vectors")
    if not all(type(z) is int for z in chain(w, low)):
        w, low = tuple(map(Fraction, w)), tuple(map(Fraction, low))
        scale = lcm(*(z.denominator for z in chain(w, low)))
        w = tuple(int(z * scale) for z in w)
        low = tuple(int(z * scale) for z in low)
    if any(not 0 < l <= x for x, l in zip(w, low, strict=True)):
        raise ValueError("require 0 < lower[i] <= weights[i]")
    b = Fraction(budget)
    if b < 0:
        raise ValueError("negative budget")
    if b == 0 and len(w) > 1 and w != low:
        raise ValueError("zero queries cannot distinguish the lower endpoint")
    total = sum(w)
    return tuple((x, l, total) for x, l in zip(w, low, strict=True)), b


def _solve(entries, budget, bits, steps):
    if type(bits) is not int or bits <= 0 or type(steps) is not int or steps <= 0:
        raise ValueError("bits and steps must be positive integers")
    groups = {}
    for weight, base, total in entries:
        if weight != base and weight != total:
            key = (weight, base, total)
            groups[key] = groups.get(key, 0) + 1
    zero = Certificate(bits, 0, (0,) * len(entries))
    rows = []
    for (weight, base, total), count in groups.items():
        den = weight * (total - weight + base)
        alpha = base * total / den
        delta = (weight - base) * (total - weight) / den
        p = weight / total
        if p and alpha and delta:
            rows.append(((weight, base, total), count, p, alpha, delta))
    if not rows or budget >= len(entries):
        return zero
    b = float(budget)
    if b == 0 or fsum(count * d for _, count, _, _, d in rows) <= b:
        return zero
    left = 0.0
    right = fsum(count * p * d for _, count, p, _, d in rows) / b
    if not 0 < right < float("inf"):
        return zero

    # x = sqrt(lambda), u = y_i / pi_i. Warm start each fixed-size Newton solve.
    # Failed or poorly conditioned searches can only weaken the verified bound.
    seeds = [a for _, _, _, a, _ in rows]
    parts = [0.0] * len(rows)
    for _ in range(steps):
        x = left + (right - left) / 2
        for j, (_, count, p, alpha, delta) in enumerate(rows):
            z = x / p
            u = seeds[j]
            for _ in range(10):
                h = hypot(z, u)
                first, second = delta / h, alpha / u
                error = first + second - 1.0
                if abs(error) < 1e-15:
                    break
                u = min(
                    1.0, max(alpha, u + error * u / (second + first * (u / h) ** 2))
                )
            seeds[j] = u
            parts[j] = count * delta / hypot(z, u)
        if fsum(parts) > b:
            left = x
        else:
            right = x

    def quantize(z):
        n, d = z.as_integer_ratio()
        return (n << bits) // d

    vals = {
        key: quantize(u) * key[0] // key[2]
        for (key, *_), u in zip(rows, seeds, strict=True)
    }
    return Certificate(bits, quantize(x), tuple(vals.get(pair, 0) for pair in entries))


def certify(weights, lower, budget, *, bits=80, steps=44):
    """Build a numerical proposal. Any nonnegative integer proposal is safe."""
    return _solve(*_problem(weights, lower, budget), bits, steps)


def _verify(entries, budget, cert):
    if type(cert.bits) is not int or cert.bits < 0 or len(cert.y) != len(entries):
        raise ValueError("bad certificate shape")
    if any(type(z) is not int or z < 0 for z in (cert.x, *cert.y)):
        raise ValueError("expected nonnegative integer witnesses")
    scale = 1 << cert.bits
    xsq = cert.x * cert.x
    result = 0
    for (weight, base, total), y in zip(entries, cert.y, strict=True):
        if weight == base or total == weight:
            continue
        rest = total - weight
        den = rest + base
        u = isqrt(xsq + y * y)
        mixed = (weight - base) * rest * u + base * total * y
        # Floor each local dual contribution to a common grid before adding.
        num = 2 * scale * total * mixed - den * (weight * scale) ** 2
        result += max(0, num // (total * total * den) - y * y)
    return max(Fraction(0), (result - budget * xsq) / (scale * scale))


def verify(weights, lower, budget, certificate):
    """Exact lower bound for the supplied weights and budget, as a Fraction."""
    return _verify(*_problem(weights, lower, budget), certificate)


def lower_bound(weights, lower, budget, *, bits=80, steps=44):
    """Bound expected squared Euclidean error. The budget counts distinct rows."""
    problem = _problem(weights, lower, budget)
    return _verify(*problem, _solve(*problem, bits, steps))


def _pool(cases, budget):
    rows = tuple(_problem(w, lo, budget)[0] for w, lo in cases)
    if not rows:
        raise ValueError("empty pool")
    count = len(rows)
    return tuple(chain.from_iterable(rows)), count * Fraction(budget), count


def pooled_lower_bound(cases, budget, *, bits=80, steps=44):
    """Equal-weight cases and a mean budget. Use a single shared multiplier."""
    entries, total, count = _pool(cases, budget)
    proposal = _solve(entries, total, bits, steps)
    return _verify(entries, total, proposal) / count


def float_down(value):
    """Preserve the inequality when reporting a verified Fraction in binary64."""
    rounded = float(value)
    return nextafter(rounded, float("-inf")) if Fraction(rounded) > value else rounded
