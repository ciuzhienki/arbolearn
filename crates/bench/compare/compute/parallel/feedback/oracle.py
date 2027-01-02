"""Exact small menus. Compare absorption of complete tickets to conditioning on discoveries."""
# usage: python3 -BS oracle.py [--fixtures]

import argparse
import itertools
from collections import defaultdict
from fractions import Fraction as F
from functools import cache


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


def normalize(xs):
    total = sum(xs)
    return tuple(F(x, total) for x in xs)


def clip(value, lo, hi):
    return min(hi, max(lo, value))


def orders(p, s, seen=frozenset()):
    """Final repeated stops and complete menus count as no further discovery."""
    b = sum(p[i] for i in seen)
    denom = 1 - (1 - s) * b
    if b:
        yield (), s * b / denom
    for i, prob in enumerate(p):
        if i not in seen:
            share = prob / denom
            yield (i,), share * s
            for rest, mass in orders(p, s, seen | {i}):
                yield (i, *rest), share * (1 - s) * mass


def tickets(p, s, x):
    """Absorb just the self-loop at each pair of discovery order and first acceptance."""

    @cache
    def visit(prefix, first):
        stay = 0
        moves = defaultdict(F)
        for i, prob in enumerate(p):
            order = prefix if i in prefix else (*prefix, i)
            accepted = i if first is None else first
            moves[order, accepted] += prob * s
            for weight, label in ((x[i] - s, accepted), (1 - x[i], first)):
                if not weight:
                    continue
                if order == prefix and label == first:
                    stay += prob * weight
                    continue
                for outcome, chance in visit(order, label).items():
                    moves[outcome] += prob * weight * chance
        return {k: mass / (1 - stay) for k, mass in moves.items()}

    result = visit((), None)
    visit.cache_clear()
    return result


def pilot(p, s, x, a, order):
    b = extra = mean = weighted = total = 0
    carry = 1
    for n, i in enumerate(order, 1):
        b += p[i]
        mean += p[i] * a[i]
        extra += p[i] * (x[i] - s)
        weighted += p[i] * (x[i] - s) * a[i]
        g = 1 - (1 - s) * b
        fail = (1 - x[i]) * (b if n == len(order) else 1 / (1 - s))
        total += carry * ((1 - fail) * a[i] + fail * weighted / (g + extra))
        carry *= fail * g / (g + extra)
    return total + carry * mean / b


def correction(p, s, x, m, known, order, *, cap=F(1), debit=True):
    """Rebuild every dense base before a recursive call. No coefficient reuse."""
    c = [s + (cap - s) * (guess - s) / (1 - s) for guess in m]
    base = normalize([p[j] * (x[j] if j in known else c[j]) for j in range(len(x))])
    if not order:
        return base
    i = order[0]
    mass = sum(p[j] for j in known)
    actual = sum(p[j] * x[j] for j in known)
    q = (1 - (1 - s) * mass) / (1 - mass + actual)
    fail = (1 - x[i]) * (mass + p[i] if len(order) == 1 else 1 / (1 - s))
    updated = cap - (max(0, c[i] - x[i]) if debit else 0)
    check(s <= updated <= cap, "negative budget")
    child = correction(p, s, x, m, known | {i}, order[1:], cap=updated, debit=debit)
    return tuple(
        b + q * ((x[i] - c[i]) * ((i == j) - b) + fail * (child[j] - b))
        for j, b in enumerate(base)
    )


def verify(p, s, x, r, count):
    """Verify exact pilot calibration, conditional means, and the negative mass cap."""
    pi = normalize([a * b for a, b in zip(p, x, strict=True)])
    a = tuple(clip(z / (q * y), 1, 1 / s) for q, y, z in zip(p, x, r, strict=True))
    joint = tickets(p, s, x)
    for i, want in enumerate(pi):
        check(sum(w for (_, j), w in joint.items() if i == j) == want, "accepted law")
    moments = defaultdict(F)
    for order, prob in orders(p, s):
        moments[order] += prob
    groups = defaultdict(F)
    for order, prob in moments.items():
        conditional = pilot(p, s, x, a, order)
        check(sum(joint.get((order, i), 0) for i in order) == prob, "order mass")
        check(
            sum(joint.get((order, i), 0) * a[i] for i in order) == conditional * prob,
            "conditional pilot moment",
        )
        groups[frozenset(order), conditional] += prob

    states = {(frozenset(), F(0)): F(1)}
    for _ in range(count - 1):
        expanded = defaultdict(F)
        for (known, acc), weight in states.items():
            for (seen, scale), prob in groups.items():
                expanded[known | seen, acc + scale] += prob * weight
        states = expanded
    check(sum(states.values()) == 1, "pilot mass")
    worst = risk = paths = 0
    for (known, acc), weight in states.items():
        inverse = acc / (count - 1)
        m = tuple(clip(z / (q * inverse), s, 1) for q, z in zip(p, r, strict=True))
        totals = [F(0)] * len(p)
        for order, prob in orders(p, s, known):
            value = correction(p, s, x, m, known, order)
            check(sum(value) == 1, "label normalization")
            neg = sum(max(0, -y) for y in value)
            check(neg <= 1 - s, "excess total negative mass")
            worst = max(worst, neg)
            for j, y in enumerate(value):
                totals[j] += prob * y
                risk += weight * prob * (y - pi[j]) ** 2
            paths += 1
            if r == pi:
                check(value == pi, "noise at agreement")
        check(tuple(totals) == pi, "conditional bias")
    return paths, worst, risk


def cases():
    for counts, low, high, paid in (
        ((1, 9), 1, 4, (1, 4)),
        ((3, 5, 2), 1, 4, (1, 3, 4)),
        ((1, 1, 1), 2, 3, (2, 3, 2)),
        ((41, 1, 7, 1), 1, 1000, (31, 999, 1, 1000)),
        ((1, 9, 2, 3), 3, 8, (3, 8, 7, 4)),
    ):
        x = tuple(F(k, high) for k in paid)
        p = normalize(counts)
        pi = normalize([q * c for q, c in zip(p, x, strict=True)])
        for r in (p, pi, tuple(reversed(pi)), normalize([10**8] + [1] * (len(p) - 1))):
            yield p, F(low, high), x, r


def fixtures():
    for p, s, x, r in cases():
        for k, n in itertools.product((2, 4), range(3)):
            lists = []
            for j in range(k):
                # Include repeated labels. Only first discoveries enter the oracle.
                seq = [(i + j + n) % len(p) for i in range(1 + (j * n) % len(p))]
                lists.append(seq + seq[:1])
            yield p, s, x, r, lists


def reference(p, s, x, r, lists, *, impute=False, inverse=False):
    ratios = [z / (q * y) for q, y, z in zip(p, x, r, strict=True)]
    a = ratios if inverse else [clip(t, 1, 1 / s) for t in ratios]
    pilots = lists if impute else lists[:-1]
    seen = set(itertools.chain.from_iterable(pilots))
    scale = sum(pilot(p, s, x, a, list(dict.fromkeys(row))) for row in pilots) / len(
        pilots
    )
    if inverse:
        out = list(r)
        for i in set(lists[-1]):
            term = (s + (1 - s) * p[i]) * (scale * x[i] - r[i] / p[i])
            for j in range(len(p)):
                out[j] += term * ((i == j) - r[j])
        return tuple(out)
    m = [clip(z / (q * scale), s, 1) for q, z in zip(p, r, strict=True)]
    final = list(dict.fromkeys(i for i in lists[-1] if i not in seen))
    return correction(p, s, x, m, seen, final)


def expected(p, s, x, r, lists):
    def mean(outputs):
        return tuple(sum(column) / len(column) for column in zip(*outputs, strict=True))

    both = (lists, [list(reversed(row)) for row in lists])
    rotated = [seq[j:] + seq[:j] for seq in both for j in range(len(seq))]
    return (
        reference(p, s, x, r, lists)
        + mean(reference(p, s, x, r, seq) for seq in rotated)
        + mean(reference(p, s, x, r, seq, impute=True) for seq in both)
        + mean(reference(p, s, x, r, seq, inverse=True) for seq in rotated)
    )


def emit():
    from independent import wanted

    for p, s, x, r, lists in fixtures():
        want = expected(p, s, x, r, lists) + wanted(p, s, x, r, lists)
        print(
            len(p),
            len(lists),
            float(s),
            *map(float, p + x + r + want),
            *(n for row in lists for n in (len(row), *row)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", action="store_true")
    if parser.parse_args().fixtures:
        emit()
    else:
        for i, (p, s, x, r) in enumerate(cases()):
            for k in (2, 4):
                paths, worst, risk = verify(p, s, x, r, k)
                print(i, k, paths, float(worst), float(risk), sep="\t", flush=True)


if __name__ == "__main__":
    main()
