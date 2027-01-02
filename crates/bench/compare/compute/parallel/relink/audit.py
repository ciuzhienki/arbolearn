"""Reverse recursion to check the exact 32-step screen before decimal output."""

from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import lcm

PAIR = tuple(product(range(2), repeat=2))
RATE = 512**2
UNIT = 2 * lcm(1, 2, 3, 4, 5, 6, 7, 8)
H = 32


def rows(mode, cue, rates, q):
    for action in range(2):
        follows = int(action == cue)
        den = q if follows else 8 - q
        one = rates[action] if action else 0
        one += mode * (64 - rates[action])
        for child, weight in enumerate((64 - one, one)):
            if weight:
                yield child, den * weight, follows, Q(3 if follows else 1, 4), Q(den, 8)


@cache
def branches(x, y, rates, q, rule):
    grouped = rule in ("Pool", "Table", "Present") and x[0] == x[1] and y[0] == y[1]
    choices = []
    for left, right in product(*(rows(x[i], y[i], rates, q) for i in range(2))):
        factors = []
        for _, _, _, p, b in (left, right):
            if rule == "Table":
                weight = p / (1 + int(grouped and left[2] == right[2]))
            elif rule in ("Single", "Present"):
                weight = Q(1, 2 if grouped else 1)
            else:
                weight = p / b / (1 + int(grouped))
            factors.append(int(weight * UNIT))
        change = right[2] - left[2]
        choices.append(((left[0], right[0]), left[1] * right[1], change, *factors))
    return grouped, choices


@cache
def reverse(y, rates, q, rule, z):
    # z encodes which terminal mode would succeed for each request.
    tilt = rule == "Table" or (q != 6 and rule in ("Path", "Pool"))
    moments, decisions = {}, {}
    extent = H if tilt else 0
    for x in PAIR:
        i, j = int(x[0] == z[0]), int(x[1] == z[1])
        moments[x] = (i, j, i, i * j, j, (1 - i) * (1 - j))
        for d in range(-extent, extent + 1):
            vote = (int(d > 0) - int(d < 0)) if i and j else j - i
            decisions[x, d] = vote, int(vote == 0)
    mass = 1
    for t in reversed(range(H)):
        new_m, new_d = {}, {}
        extent = t if tilt else 0
        mass *= RATE
        for x in PAIR:
            linked, paths = branches(x, y, rates, q, rule)
            a = b = aa = ab = bb = empty = 0
            for child, p, _, u, v in paths:
                i, j, ii, ij, jj, zero = moments[child]
                a += p * u * i
                b += p * v * j
                aa += p * u * u * ii
                ab += p * u * v * ij
                bb += p * v * v * jj
                empty += p * zero
            if linked:
                a = b = a + b
                aa = ab = bb = aa + 2 * ab + bb
            new_m[x] = a, b, aa, ab, bb, empty
            for d in range(-extent, extent + 1):
                if linked:
                    vote = (int(d > 0) - int(d < 0)) * (mass - empty)
                    tie = mass if d == 0 else empty
                else:
                    vote = tie = 0
                    for child, p, change, _, _ in paths:
                        v0, t0 = decisions[child, d + change if tilt else 0]
                        vote += p * v0
                        tie += p * t0
                new_d[x, d] = vote, tie
        decisions, moments = new_d, new_m
    a, b, aa, ab, bb, _ = moments[0, 1]
    vote, tie = decisions[(0, 1), 0]
    return (
        Q(b - a, mass * UNIT**H),
        Q(aa - 2 * ab + bb, mass * UNIT ** (2 * H)),
        Q(mass + vote, 2 * mass),
        Q(tie, mass),
    )


def check(theta, accuracy, rates, q, rule):
    true = [Q(0), Q(0)]
    values = [Q(0)] * 4
    for y, z in product(PAIR, repeat=2):
        prob = Q(1)
        for i in range(2):
            prob *= Q(theta if z[i] else 8 - theta, 8)
            prob *= Q(accuracy if y[i] == z[i] else 4 - accuracy, 4)
        for i in (0, 1):
            good = Q(3 if z[i] == y[i] else 1, 4) * rates[z[i]] / 64
            bad = Q(1 if z[i] == y[i] else 3, 4) * rates[1 - z[i]] / 64
            keep = (1 - good - bad) ** H
            hit = (1 - keep) * good / (good + bad) + keep * int(z[i] == i)
            true[i] += prob * hit
        if rule == "Common":
            if y[0] != y[1] or z[0] != z[1]:
                continue
            gap = keep * (2 * z[0] - 1)
            result = (gap, keep, (1 + gap) / 2, 1 - keep)
            prob = Q(theta if z[0] else 8 - theta, 8) * Q(
                accuracy if y[0] == z[0] else 4 - accuracy, 4
            )
        else:
            result = reverse(y, rates, q, rule, z)
        for i, v in enumerate(result):
            values[i] += prob * v
    gap = true[1] - true[0]
    mu, square, choice, tie = values
    loss = max(gap, 0) * (1 - choice) + max(-gap, 0) * choice
    return gap, (
        mu - gap,
        square - 2 * gap * mu + gap**2,
        choice,
        tie,
        max(true) - loss,
        loss,
    )


def main():
    from screen import cases

    total = 0
    for a, t, x, y, q, m, gap, stats in cases():
        if check(t, a, (x, y), q, m) != (gap, stats):
            raise ArithmeticError((a, t, x, y, q, m))
        total += 1
    if total != 288:
        raise ArithmeticError(total)
    print(f"{total} exact rows agree")


if __name__ == "__main__":
    main()
