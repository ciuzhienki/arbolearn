"""Exact checks for the signed reference on small complete menus."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations, product

import linear
import signed

if not __debug__:
    raise RuntimeError("require rational checks")


def neg(y):
    return sum(-v for v in y if v < 0)


def verify_norm(y, x, s, c):
    assert sum(y) == 1
    assert min(y) >= -(1 - s)
    assert all(
        z >= min(0, x[i] - (1 if c is None or isinstance(c, str) else c))
        for i, z in enumerate(y)
    )
    if c == s:
        assert min(y) >= 0
    if c in ("budget", "min", "integer"):
        v = 1 - s
        assert neg(y) <= v
        assert max(y) <= 1 + v
        assert sum(abs(z) for z in y) <= 1 + 2 * v
        assert sum(z * z for z in y) <= (1 + v) ** 2 + v * v


def verify_menu(prior, low, high, k, m):
    n = len(m)
    labels = range(n)
    s = F(low, high)
    x = [F(z, high) for z in m]
    total = sum(prior[i] * m[i] for i in labels)
    target = tuple(F(prior[i] * m[i], total) for i in labels)
    modes = (s, F(1), None, "min", "budget", "integer")
    totals = defaultdict(lambda: [F(0)] * (n + 1))
    examples = 0
    mass = total_negative = F(0)
    for d in range(1, n + 1):
        for order in permutations(labels, d):
            args = prior, low, high, k, order
            paid = {i: m[i] for i in order}
            paths = signed.history(*args)
            probability = sum(paths.values())
            mass += probability
            for c in modes:
                obs, y = signed.sequence(*args, paid, c)
                assert (obs, y) == linear.sequence(*args, paid, c)
                assert obs == probability
                verify_norm(y, x, s, c)
                if c == "min":
                    total_negative += obs * neg(y)
                for (h, stop), w in paths.items():
                    z = signed.fold(prior, low, high, order, paid, h, stop, c)
                    verify_norm(z, x, s, c)
                    if c == "min":
                        assert neg(z) <= min(x[i] for i in order[:h]) - min(
                            x[i] for i in order
                        )
                    if c in ("budget", "integer"):
                        remaining = 1 - s
                        for j in range(1, h):
                            mean = sum(x[i] for i in order[:j]) / j
                            if c == "integer":
                                mean = F((high * mean) // 1, high)
                            remaining -= max(0, min(remaining + s, mean) - x[order[j]])
                        assert min(x[i] for i in order[:h]) - s <= remaining <= 1 - s
                        assert neg(z) <= remaining
                    assert neg(z) <= (1 - s) * (d - h)
                    row = totals[c, order[:h]]
                    row[n] += w
                    for i in labels:
                        row[i] += w * z[i]
                examples += 1
    assert mass == 1
    for row in totals.values():
        assert tuple(v / row[n] for v in row[:n]) == target
    assert total_negative <= (1 - s) * F((k - 1) ** (k - 1), k**k)
    return examples


def certificate():
    n, k, l, h, a, b, w = 256, 4, 6171993, 45605201, 16445005, 17116138, 2**24
    u = F(h - a, h - l)
    r = 1 - F((n - 1) * l, (n - 1) * l + h) ** k
    z, t, y = F(a, a + (n - 1) * b), F(b, b + (n - 1) * a), F(l, l + (n - 1) * a)
    assert (1 - r) * z > y
    lower = n * ((1 - r) * z - y) ** 2 / (r * (1 - r))
    assert lower > F(93814339, 10**10)
    print("Expected union", float(n * r), "nonnegative lower", float(lower))
    assert F(9, 4) * (1 - u * u) >= 1
    delta = F(b - a, h)
    constant = F(max(b - w, w - a), h)
    assert t < 2 * z
    v = constant * (1 + u * F(h, n * a))
    sharper = v * v * ((1 - z - t) / (1 - u * u) + (2 * t - z) / (1 - u) ** 2)
    assert sharper < F(126486, 10**9)
    print("Fixed directional bound", float(sharper))
    for name, d, released in (
        ("min", delta, 1 + delta),
        ("mean or either budget", delta, 1 + delta / (1 - u)),
        ("fixed", constant, 1 + constant / (1 - u)),
    ):
        upper = (
            F((a + b) ** 2, 4 * a * b)
            * d
            * d
            * (F(3, 2) + released * F(h, 16 * a)) ** 2
        )
        assert upper < F(613748, 10**9) < lower
        print(name, "squared risk <=", float(upper), "factor", float(lower / upper))


def integer_cap():
    # Rounding the prefix mean down changes the unseen weight from 5/2 to 2.
    args = (1, 1, 1), 1, 4, (0, 1), {0: 1, 1: 4}, 2, None
    assert signed.fold(*args, "budget")[-1] == F(1, 3)
    assert signed.fold(*args, "integer")[-1] == F(2, 7)
    # A single unit of remaining budget doubles the imputation on the heavy unseen label.
    high = 2**64 - 1
    prior = (2, 1, 3, high - 6)
    inputs = prior, 1, high
    two = signed.fold(*inputs, (0, 1), {0: high, 1: 2}, 2, None, "integer")
    assert two[-1] == F(2 * (high - 6), 4 * high - 4)
    three = signed.fold(*inputs, (0, 1, 2), {0: high, 1: 2, 2: 1}, 3, None, "integer")
    assert three[-1] == F(high - 6, 3 * high - 1)


def extremes():
    for c in (None, "min", "budget", "integer", F(1)):
        prob, y = signed.sequence((7, 1), 1, 2, 2, (0, 1), {0: 2, 1: 1}, c)
        assert (prob, y) == (F(175, 648), (F(133, 125), -F(8, 125)))
    # The full order does not reveal where the pilot stopped. Conditioning a second time can change the mean.
    _, one = signed.sequence((7, 1), 1, 2, 2, (0,), {0: 2}, F(1))
    _, both = signed.sequence((7, 1), 1, 2, 2, (0, 1), {0: 2, 1: 1}, F(1))
    assert (7 * one[1] + 2 * both[1]) / 9 == F(83, 1000) != F(1, 15)
    p = (1, 1, 1, 1, 10**6)
    args = p, 1, 2, 4, (0, 1, 2, 3), {0: 2, 1: 2, 2: 2, 3: 1}
    for c in ("min", "budget", "integer"):
        prob, y = signed.sequence(*args, c)
        assert y[3] < -F(49999, 100000) and y[4] > F(149998, 100000)
        assert neg(y) <= F(1, 2)
    args = (
        (*([1] * 16), 10**6),
        1,
        2,
        4,
        tuple(range(16)),
        {i: 2 if i < 8 else 1 for i in range(16)},
    )
    for c in (None, "min", "budget", "integer"):
        prob, y = signed.sequence(*args, c)
        assert (prob, y) == linear.sequence(*args, c)
        if c is None:
            assert y[-1] > 2
        else:
            assert neg(y) <= F(1, 2)
        print("Rare order", c, float(prob), float(y[-1]))


def run():
    top = 2**64 - 1
    cases = [
        ((1,), 1, 2, 4, (1,)),
        ((1, top - 1), top - 2, top, 3, (top - 1, top)),
        ((1, top - 4, 3), 1, top, 4, (top, top - 1, 1)),
        ((2, 1, 3, top - 6), 1, top, 4, (top, 2, 1, top - 1)),
        ((2, 3, 1, 4), 2, 9, 4, (9, 3, 6, 2)),
    ]
    for n in (2, 3):
        for m in product((1, 2, 3), repeat=n):
            for k in (2, 4):
                cases.append(((1, 2, 4)[:n], 1, 3, k, m))
    print(
        "Menus", len(cases), "conditional labels", sum(verify_menu(*z) for z in cases)
    )


if __name__ == "__main__":
    certificate()
    integer_cap()
    extremes()
    run()
