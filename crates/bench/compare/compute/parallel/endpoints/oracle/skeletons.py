"""Exact endpoint laws for small menus with positive integer priors and strict bounds."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import groupby, product


def append(word, label):
    """Update a prefix by moving any earlier second copy to the end."""
    if word.count(label) == 2:
        k = word.index(label, word.index(label) + 1)
        word = word[:k] + word[k + 1 :]
    return word + (label,)


def block(word):
    """Within a cycle, only the order after the latest discovery can change."""
    cut = max((word.index(i) + 1 for i in word), default=0)
    return len(word), -cut, word[:cut], tuple(sorted(word[cut:]))


def flow(incoming, links, probabilities):
    """Solve for total visits from arrivals and internal transitions."""
    n = len(incoming)
    rows = [[F(i == j) for j in range(n)] + rhs for i, rhs in enumerate(incoming)]
    for a, b, i in links:
        rows[b][a] -= probabilities[i]
    for i, pivot in enumerate(rows):
        rows[i] = [v / pivot[i] for v in pivot]
        for j, row in enumerate(rows):
            if j != i and row[i]:
                rows[j] = [v - row[i] * x for v, x in zip(row, rows[i], strict=True)]
    return [row[n:] for row in rows]


def raw(prior, low, high, multipliers):
    """Return P(endpoints, winner) by stepping the original process until a terminal ticket."""
    if not 1 <= len(prior) <= 3:
        raise ValueError("the reference covers one to three actions")
    labels = range(len(prior))
    total = sum(prior) * high
    terminal = [F(p * low, total) for p in prior]
    more = [F(p * (high - low), total) for p in prior]
    accept = [F(p * (multipliers[i] - low), total) for i, p in enumerate(prior)]
    reject = [more[i] - accept[i] for i in labels]
    states = (
        s
        for n in range(2 * len(prior) + 1)
        for s in product(labels, repeat=n)
        if all(s.count(i) <= 2 for i in labels)
    )
    live = defaultdict(F, {(): F(1)})
    decided = defaultdict(lambda: [F(0)] * len(prior))
    final = defaultdict(lambda: [F(0)] * len(prior))
    for _, words in groupby(sorted(states, key=block), block):
        group = list(words)
        slots = {s: j for j, s in enumerate(group)}
        edges = [(a, append(s, i), i) for a, s in enumerate(group) for i in labels]
        internal = [(a, slots[t], i) for a, t, i in edges if t in slots]
        active = flow([[live[s]] for s in group], internal, reject)
        for a, b, i in internal:
            decided[group[b]][i] += active[a][0] * accept[i]
        fixed = flow([decided[s] for s in group], internal, more)
        for a, t, i in edges:
            for j in labels:
                mass = fixed[a][j] + (active[a][0] if i == j else 0)
                final[t][j] += mass * terminal[i]
            if t not in slots:
                live[t] += active[a][0] * reject[i]
                decided[t][i] += active[a][0] * accept[i]
                for j in labels:
                    decided[t][j] += fixed[a][j] * more[i]
    return {s: tuple(row) for s, row in final.items()}


def generate(prior, low, high):
    """Enumerate all forward discoveries and backward last occurrences with their masses."""
    total = high * sum(prior)
    prefix = [p * (high - low) for p in prior]

    def forward(first, mass):
        limit = total - sum(prefix[i] for i in first)
        for i, p in enumerate(prior):
            if i not in first:
                yield from forward(first + (i,), mass * F(prefix[i], limit))
            yield from reverse(first, (i,), mass * F(low * p, limit))

    def reverse(first, tail, mass):
        if not first:
            yield tail, mass
            return
        missing = set(first).difference(tail)
        stop = total - sum(prefix[i] for i in first)
        limit = stop + sum(prefix[i] for i in missing)
        for i in sorted(missing):
            yield from reverse(first, (i,) + tail, mass * F(prefix[i], limit))
        yield from reverse(first[:-1], (first[-1],) + tail, mass * F(stop, limit))

    yield from forward((), F(1))


def condition(prior, low, high, multipliers, word):
    """Return P(endpoints) and the winner distribution given these endpoints."""
    total = high * sum(prior)
    mass = live = F(1)
    won = [F(0)] * len(prior)
    for k, i in enumerate(word):
        crossing = set(word[:k]).intersection(word[k:])
        stop = total - sum(prior[j] * (high - low) for j in crossing)
        success = {j: prior[j] * (multipliers[j] - low) for j in crossing}
        limit = stop + sum(success.values())
        for j, weight in success.items():
            won[j] += live * F(weight, limit)
        live *= F(stop, limit)
        last = k == len(word) - 1
        mass *= F(prior[i] * (low if last else high - low), stop)
        chance = 1 if last else F(multipliers[i] - low, high - low)
        won[i] += live * chance
        live *= 1 - chance
    return mass, tuple(won)
