"""Independent rational oracle for the discovery-conditioned signed label.

Positive integer priors need not sum to one. Only paid[i] for i in order is read. Supply integer multipliers, and c as a normalized Fraction or None for the prefix mean. Use 'min' for the running minimum or 'budget' for the mean subject to the running negative-mass budget. The 'integer' rule rounds the mean multiplier down before applying the cap. This literal history calculation targets small menus.
"""

from collections import defaultdict
from fractions import Fraction as F


def history(prior, low, high, k, order):
    """Joint mass of (order, pilot size, final discovery stops).

    A flag of None means the last list has no new discovery.
    """
    n = len(order)
    if k < 2 or not 0 < low < high or not prior or min(prior) <= 0:
        raise ValueError("invalid menu")
    if not n or len(set(order)) != n or not 0 <= min(order) <= max(order) < len(prior):
        raise ValueError("invalid order")
    incoming = defaultdict(lambda: defaultdict(F))
    incoming[0, 0][0] = F(1)
    joint = defaultdict(F)
    total = sum(prior) * high
    for closed in range(k):
        for seen in range(n + 1):
            arrivals = incoming.pop((closed, seen), {})
            if not arrivals:
                continue
            known = set(order[:seen])
            loop = 0
            edges = []
            for i, weight in enumerate(prior):
                new = i not in known
                if new and (seen == n or order[seen] != i):
                    continue
                for stop, width in ((0, high - low), (1, low)):
                    if new or stop:
                        edges.append((closed + stop, seen + new, width * weight))
                    else:
                        loop += width * weight
            for lists, size, weight in edges:
                for h, arrival in arrivals.items():
                    mass = arrival * F(weight, total - loop)
                    if lists < k:
                        pilot = size if closed < lists == k - 1 else h
                        incoming[lists, size][pilot] += mass
                    elif size == n:
                        joint[h, None if h == n else size > seen] += mass
    return dict(joint)


def fold(prior, low, high, order, paid, h, stop, c=None):
    """Output on one possible history, with no integration of the last stop."""
    if c is not None and c not in ("min", "budget", "integer"):
        c = F(c)
        if not F(low, high) <= c <= 1:
            raise ValueError("imputation outside bounds")
    if not 1 <= h <= len(order) or (stop is None) != (h == len(order)):
        raise ValueError("invalid pilot or stop flag")
    m = {i: paid[i] for i in order}
    if not all(low <= x <= high for x in m.values()):
        raise ValueError("multiplier outside bounds")
    if c in ("budget", "integer"):
        # Every pilot shares the cap computed from the full prefix.
        cap = high
        fills = []
        for j, label in enumerate(order, 1):
            if fills:
                cap -= max(0, fills[-1] - m[label])
            total = sum(m[i] for i in order[:j])
            mean = total // j if c == "integer" else F(total, j)
            fills.append(min(cap, mean))
    result = None
    for j in reversed(range(h, len(order) + 1)):
        head = set(order[:j])
        if c == "min":
            fill = min(m[i] for i in head)
        elif c in ("budget", "integer"):
            fill = fills[j - 1]
            assert min(m[i] for i in head) <= fill
        elif c is None:
            fill = F(sum(m[i] for i in head), j)
        else:
            fill = c * high
        w = [p * (m[i] if i in head else fill) for i, p in enumerate(prior)]
        total = sum(w)
        b = [F(z, total) for z in w]
        if result is None:
            result = b
            continue
        old = sum(prior[i] for i in head)
        outside = high * (sum(prior) - old)
        cap = outside + sum(prior[i] * m[i] for i in head)
        q = F(outside + low * old, cap)
        i = order[j]
        continued = not (j + 1 == len(order) and stop)
        alpha = q * F(m[i] - fill, high)
        carry = q * F(high - m[i], high - low) if continued else F(0)
        result = [
            (1 - carry - alpha) * y + carry * z + (alpha if u == i else 0)
            for u, (y, z) in enumerate(zip(b, result, strict=True))
        ]
    return tuple(result)


def sequence(prior, low, high, k, order, paid, c=None):
    """Return (P(order), E[Y | order]) with a dense tuple in original label order."""
    joint = history(prior, low, high, k, order)
    probability = sum(joint.values())
    result = [F(0)] * len(prior)
    for (h, stop), mass in joint.items():
        value = fold(prior, low, high, order, paid, h, stop, c)
        for i, v in enumerate(value):
            result[i] += mass * v
    return probability, tuple(z / probability for z in result)
