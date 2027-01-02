"""Exact small-menu oracle for the two discovery backups. All label indices start at zero."""

from collections import defaultdict
from fractions import Fraction as F


def flow(prior, low, high, k, order):
    """Joint masses for this order, pilot size, and whether its final discovery stopped the last list."""
    if k < 2 or not 0 < low < high or not prior or min(prior) <= 0:
        raise ValueError(
            "expected positive weights, strict bounds and at least two lists"
        )
    d = len(order)
    if not d or len(set(order)) != d or not 0 <= min(order) <= max(order) < len(prior):
        raise ValueError("expected distinct labels from this menu")
    total = sum(prior) * high
    incoming = defaultdict(lambda: defaultdict(F))
    incoming[0, 0][0] = F(1)
    result = defaultdict(F)
    for closed in range(k):
        for n in range(d + 1):
            arrivals = incoming.pop((closed, n), {})
            if not arrivals:
                continue
            known = set(order[:n])
            loop = 0
            edges = []
            for i, weight in enumerate(prior):
                fresh = i not in known
                if fresh and (n == d or i != order[n]):
                    continue
                for stop, width in ((0, high - low), (1, low)):
                    if stop or fresh:
                        edges.append((closed + stop, n + fresh, weight * width))
                    else:
                        loop += weight * width
            # Wrong discoveries lose their mass. Only a repeat that continues can revisit this state.
            for lists, seen, weight in edges:
                for h, arrival in arrivals.items():
                    mass = arrival * F(weight, total - loop)
                    if lists < k:
                        pilot = seen if closed < lists == k - 1 else h
                        incoming[lists, seen][pilot] += mass
                    elif seen == d:
                        result[h, None if h == d else seen > n] += mass
    return dict(result)


def _path(prior, low, high, order, paid, h, terminal):
    """Evaluate one possible history by folding integer mixtures from the end."""

    def anchor(n):
        menu = order[:n]
        weights = [prior[i] * paid[i][0] for i in menu]
        total = sum(weights)
        mean = (
            sum(w * F(paid[i][1]) for i, w in zip(menu, weights, strict=True)) / total
        )
        mass = sum(prior[i] for i in menu)
        excess = total - low * mass
        other = low * mass + high * (sum(prior) - mass)
        return mean, excess, other

    first = second = anchor(len(order))[0]
    for n in reversed(range(h, len(order))):
        score, extra, rest = anchor(n)
        m, value = paid[order[n]]
        value = F(value)
        center = (high * extra * score + m * rest * value) / (high * extra + m * rest)
        if terminal and n == len(order) - 1:
            first = center
            second = (extra * score + rest * value) / (extra + rest)
        else:
            old = (high - low) * extra
            new = (m - low) * rest
            future = (high - m) * rest
            total = old + new + future
            first = ((old + new) * center + future * first) / total
            second = (old * score + new * value + future * second) / total
    return first, second


def sequence(prior, low, high, k, order, paid):
    """Return the order probability and both conditional payoffs as fractions."""
    joint = flow(prior, low, high, k, order)
    for i in order:
        if not low <= paid[i][0] <= high:
            raise ValueError("multiplier outside declared bounds")
    first = second = F(0)
    for (h, terminal), mass in joint.items():
        y, z = _path(prior, low, high, order, paid, h, terminal)
        first += mass * y
        second += mass * z
    probability = sum(joint.values())
    return probability, first / probability, second / probability
