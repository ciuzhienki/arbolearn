"""Independent exact check using stop generating functions and forward affine composition."""

from fractions import Fraction as F


def weights(p, s, k, order):
    """Mass by pilot size. The generating function excludes the forced final stop."""
    v = 1 - s
    b = [F(0)]
    g = [F(1)]
    pilot = [F(0)]
    poly = [s] + [0] * (k - 1)
    for j, i in enumerate(order):
        b.append(b[-1] + p[i])
        g.append(1 - v * b[-1])
        if j:
            poly = [
                v * coeff + (s * poly[r - 1] if r else 0)
                for r, coeff in enumerate(poly)
            ]
        for r, coeff in enumerate(poly):
            last = poly[r - 1] if r else 0
            poly[r] = (p[i] * coeff + s * b[-1] * last) / g[-1]
        pilot.append(poly[k - 2])
    d = len(order)
    suffix = s / g[d]
    w = [F(0)] * (d + 1)
    w[d] = pilot[d] * suffix * b[d]
    for h in reversed(range(1, d)):
        suffix *= p[order[h]] / g[h]
        w[h] = pilot[h] * suffix
        suffix *= v
    assert sum(w) == poly[k - 1]
    return w, b, g


def sequence(prior, low, high, k, order, paid, c=None):
    """O(n+kd) rational arithmetic operations. Unscaled masses here may be tiny."""
    total = sum(prior)
    p = [F(z, total) for z in prior]
    m = {i: paid[i] for i in order}
    x = {i: F(value, high) for i, value in m.items()}
    d = len(order)
    s = F(low, high)
    v = 1 - s
    w, b, g = weights(p, s, k, order)
    mass = sum(w)
    add = [F(0)] * len(p)
    prefix = [F(0)]
    scale = [F(0)]
    carry = known = meansum = F(0)
    smallest = F(1)
    budget = v
    units = high - low
    excess = 0
    for h, old in enumerate(order, 1):
        carry += w[h]
        known += p[old] * x[old]
        meansum += x[old]
        smallest = min(smallest, x[old])
        fill = smallest if c == "min" else meansum / h if c is None else c
        if c == "budget":
            fill = s + min(meansum / h - s, budget)
            assert smallest <= fill <= meansum / h
        elif c == "integer":
            excess += m[old] - low
            offset = min(units, excess // h)
            fill = F(low + offset, high)
            assert smallest <= fill <= meansum / h
        if h < d:
            i = order[h]
            if c == "budget":
                budget -= max(0, fill - x[i])
                assert 0 <= budget <= v
            elif c == "integer":
                units -= max(0, offset - (m[i] - low))
                assert 0 <= units <= high - low
            cap = known + 1 - b[h]
            q = g[h] / cap
            stop = g[d] if h + 1 == d else 0
            rate = (1 - x[i]) / v
            add[i] = carry * q * (x[i] - fill)
            released = carry * (
                (known - s * b[h]) / cap
                + q * ((fill - s) + s * (x[i] - s) / v + stop * rate)
            )
            carry *= q * rate * (1 - stop)
        else:
            released = carry
        assert released >= 0
        unit = released / (known + (1 - b[h]) * fill)
        scale.append(unit)
        prefix.append(prefix[-1] + unit * fill)
    result = [p_i * prefix[-1] / mass for p_i in p]
    suffix = F(0)
    for h in reversed(range(1, d + 1)):
        i = order[h - 1]
        suffix += scale[h]
        result[i] = (add[i] + p[i] * (prefix[h - 1] + x[i] * suffix)) / mass
    return mass, tuple(result)
