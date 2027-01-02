"""Integrate a two-stage estimator over the hidden repeats of one ticket list."""


def edges(p, s, m, observed, order):
    """Yield conditional (proxy, teacher, probability) triples.

    The missing probability is a proxy rejection. The inputs can be
    fractions for an exact calculation. Read only the scores in order.
    """
    v = 1 - s
    stats = []
    b = 0
    dx = dm = reach = 1
    for pos, i in enumerate(order):
        b += p[i]
        g = 1 - v * b
        dx -= p[i] * (1 - observed[i])
        dm -= v * p[i] * (1 - m[i])
        # A final discovery continues only before a terminal repeat.
        tau = v * b if pos == len(order) - 1 else 1
        alpha = reach * tau
        stats.append((g, dx, dm, tau, alpha))
        reach = alpha * (1 - m[i]) * g / dm
    target = {i: p[i] / b for i in order}
    repeated = dict.fromkeys(order, 0)
    for pos in reversed(range(len(order))):
        i = order[pos]
        g, dx, dm, tau, alpha = stats[pos]
        accept = (observed[i] - s) / v
        for column, j in enumerate(order):
            first = p[j] * (observed[j] - s) if column <= pos else 0
            tail = (g * target[j] + first) / dx
            target[j] = tau * (1 - accept) * tail
            if j == i:
                target[j] += 1 - tau * (1 - accept)
            # Success on a repeated i can occur in every suffix block
            # from this discovery onward. Accumulate them in one vector.
            repeated[j] += alpha * (1 - m[i]) * v * tail / dm
            prob = m[i] * (alpha * tail + p[i] * repeated[j])
            yield i, j, prob


def prepare(p, s, m):
    if not (0 < s < 1 and len(p) == len(m) and sum(p) == 1):
        raise ValueError("invalid prior or floor")
    if not all(p[i] > 0 and s <= m[i] <= 1 for i in range(len(p))):
        raise ValueError("invalid prior or proxy")
    mass = [a * b for a, b in zip(p, m, strict=True)]
    total = sum(mass)
    q = (1 - s) * total / (s + (1 - s) * total)
    return [value / total for value in mass], q


def label(p, s, m, observed, order):
    """Unbiased total-mass-one signed label in exact arithmetic."""
    u, q = prepare(p, s, m)
    if (
        not order
        or len(order) != len(set(order))
        or any(i not in range(len(p)) or not s <= observed[i] <= 1 for i in order)
    ):
        raise ValueError("invalid discovery order or score")
    for i, j, prob in edges(p, s, m, observed, order):
        if i != j and prob:
            left = observed[i] * m[j]
            right = observed[j] * m[i]
            correction = prob * (left - right) / (q * (left + right))
            u[i] += correction
            u[j] -= correction
    return tuple(u)


def both(p, s):
    """Inclusion probability of both labels of a binary menu."""
    product = p * (1 - p)
    return (1 - s * s) * product / (s + (1 - s) ** 2 * product)


def binary(p, s, m, observed):
    """Sharp two-action estimator. Observing a single label never moves it."""
    if len(p) != 2 or set(observed) not in ({0}, {1}, {0, 1}):
        raise ValueError("expected a nonempty subset of two labels")
    u, _ = prepare(p, s, m)
    if any(not s <= x <= 1 for x in observed.values()):
        raise ValueError("invalid observed score")
    if len(observed) == 2:
        pi, _ = prepare(p, s, [observed[0], observed[1]])
        probability = both(p[0], s)
        u[0] += (pi[0] - u[0]) / probability
        u[1] = 1 - u[0]
    return tuple(u)
