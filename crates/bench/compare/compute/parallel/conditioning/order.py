"""Conditional payoff given only first occurrences in the concatenated lists."""

from fractions import Fraction
from operator import truediv


def sequence(prior, low, high, k, order, paid, *, rational=False):
    """Return the mean of one anchor fold given the order and its likelihood."""
    if not (0 < low < high and k >= 2 and order and len(set(order)) == len(order)):
        raise ValueError("empty order, repeats, width or bounds")
    if any(p <= 0 for p in prior):
        raise ValueError("positive priors required")
    d = len(order)
    total = sum(prior)
    div = Fraction if rational else truediv
    nu = div(high - low, high)
    b, g, w, gap, a = [[x] for x in (0, 1, 1, 0, 0)]
    rem, lift, p, x, q = [[0] for _ in range(5)]
    mass = norm = moment = 0
    chance = 1
    for label in order:
        if not 0 <= label < len(prior):
            raise ValueError("invalid index")
        m, score = paid[label]
        if not low <= m <= high or not -1 <= score <= 1:
            raise ValueError("invalid score or multiplier")
        weight = prior[label]
        mass += weight
        norm += weight * m
        moment += weight * m * score
        p.append(div(weight, total))
        b.append(div(mass, total))
        g.append(div((total - mass) * high + mass * low, total * high))
        w.append(div((total - mass) * high + norm, total * high))
        gap.append(div(norm - mass * low, total * high))
        a.append(div(moment, norm))
        rem.append(div(high - m, high))
        lift.append(div(m - low, high))
        x.append(div(m, high))
        q.append(score)
        chance *= nu * p[-1] / g[-1]

    z = [1] + [0] * d
    for _ in range(k - 1):
        v = [0]
        for h in range(1, d + 1):
            v.append(v[-1] + g[d] * z[h - 1] + nu * g[d] * b[h] / g[h] * z[h])
        z = v

    norm = z[d] * nu * b[d]
    value = norm * a[d]
    for h in range(1, d):
        coeff = z[h] * g[d] / g[h]
        norm += coeff
        running = terminal = 0
        for i in range(h + 1, d + 1):
            own = g[h] * x[i]
            pilot = gap[h] + div(low, high) * b[h] * rem[i]
            score = (own * q[i] + pilot * a[h]) / (own + pilot)
            between = (g[h] * lift[i] + nu * gap[h]) / (nu * w[h]) * score
            end = rem[i] * g[d] / (nu * w[h]) * score
            running += p[i] * between
            terminal += p[i] * end
            f = between + rem[i] / w[i] * running
            if i == d:
                f += end + rem[i] / w[i] * terminal
            value += coeff * f
            coeff *= g[i] * rem[i] / (nu * w[i])
    return value / norm, chance * (div(low, high - low) / g[d]) ** k * norm
