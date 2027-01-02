"""Check the complete inequality using arbitrary precision integers.

Expand in the *original* six scores. Polarize by substitution, clear denominators from the opposite end, then translate scores into gaps.
"""
# usage: python3 -BS independent.py [--rust CERTIFICATE] [--case LEFT RIGHT]

import argparse
import subprocess
from collections import defaultdict
from functools import cache
from itertools import combinations, permutations
from math import comb
from pathlib import Path

# Separate exponents by six bits. Even after elevation the total is at most 54.
T = [1 << (6 * i) for i in range(6)]
PAIRS = list(combinations(range(6), 2))


def edge(i, j):
    return min(i, j), max(i, j)


def terms(below, threshold, scale=1):
    """Sum over ordered assignments. Linear forms are lists of signed terms."""
    raw = defaultdict(lambda: defaultdict(int))
    values = [[(e, scale)] for e in T]
    h = [threshold if i < below else t for i, t in enumerate(values)]
    s = [t if i < below else threshold for i, t in enumerate(values)]

    def q(i, j, k):
        terms = []
        if i < below:
            terms.extend((e + T[j], v) for e, v in threshold)
            terms.append((T[i] + T[j], -scale))
        if j >= below:
            terms.append((T[j] + T[k], scale))
            terms.extend((e + T[k], -v) for e, v in threshold)
        return terms

    def add(factors, left, right, points):
        poly = raw[tuple(sorted(factors))]
        for x, a in left:
            for y, b in right:
                for z, c in points:
                    poly[x + y + z] += a * b * c

    for a, b, c, d, e, f in permutations(range(6)):
        ab = (edge(a, b),) * 2
        add(
            ab,
            h[e],
            h[f],
            [(T[b] + T[d], 57 * 8), (T[c] + T[d], -24 * 8), (T[a] + T[b], -6 * 8)],
        )
        triangle = ab + (edge(a, c), edge(b, c)) * 2
        add(triangle, h[e], h[f], [(T[c] + T[d], 8 * 8), (T[b] + T[c], 4 * 8)])
        add(ab + (edge(c, d),) * 2, h[e], h[f], [(T[b] + T[d], 27)])
        add(ab, s[a], s[b], [(T[e] + T[f], -27 * 8)])
        add((edge(a, c), edge(a, b)), s[a], q(b, c, d), [(T[f], -54 * 8)])
        add((edge(a, d), edge(b, c)), q(a, b, e), q(c, d, f), [(0, -27 * 8)])
    return raw


@cache
def square(k):
    return terms(k, [] if not k else [(T[k - 1], 1)])


def interpolate(left, right):
    # The Rust normalization includes both orders of the product.
    if right <= 6:
        a = square(left)
        if left == right:
            return [(2, a)]
        twice_mid = [(T[right - 1], 1)]
        if left:
            twice_mid.append((T[left - 1], 1))
        return [(1, terms(left, twice_mid, 2)), (-1, a), (-1, square(right))]
    # At t_max + z t_max the value is A+2Bz+Cz². Use z=0,1,2.
    a, b, c = square(6), terms(6, [(T[5], 2)]), terms(6, [(T[5], 3)])
    if left == 7:
        return [(1, a), (-2, b), (1, c)]
    return [(-3, a), (4, b), (-1, c)]


def clear(left, right):
    current = defaultdict(lambda: defaultdict(int))
    for multiple, groups in interpolate(left, right):
        for key, terms in groups.items():
            target = current[key]
            for powers, coeff in terms.items():
                target[powers] += multiple * coeff
    if (left, right) == (6, 7):
        for target in current.values():
            for powers, coeff in target.items():
                assert coeff % 2 == 0
                target[powers] = coeff // 2
    for a, b in PAIRS:
        following = defaultdict(lambda: defaultdict(int))
        aa, ab, bb = T[a] * 2, T[a] + T[b], T[b] * 2
        for key, poly in current.items():
            k = key.count((a, b))
            assert k in (0, 1, 2)
            out = following[tuple(e for e in key if e != (a, b))]
            for powers, v in poly.items():
                if v:
                    out[powers + aa] += v if k != 1 else -v
                    if k != 1:
                        out[powers + ab] += (2 - 2 * k) * v
                    out[powers + bb] += v
        current = following
    assert list(current) == [()]
    return current[()]


def translate(poly):
    # Replace t_i by gap_i + t_(i-1), starting at the right.
    for i in range(5, 0, -1):
        step = T[i - 1] - T[i]
        binomial = [[(j * step, comb(n, j)) for j in range(n + 1)] for n in range(35)]
        out = defaultdict(int)
        for powers, v in poly.items():
            if v:
                for shift, scale in binomial[(powers >> (6 * i)) & 63]:
                    out[powers + shift] += v * scale
        poly = out
    return poly


def ordered(degree, i=0):
    if i == 5:
        yield degree * T[i]
        return
    for v in range(degree + 1):
        for higher in ordered(degree - v, i + 1):
            yield v * T[i] + higher


def compare(poly, reply):
    assert len(reply) == 16 * comb(39, 5)
    for j, powers in enumerate(ordered(34)):
        value = int.from_bytes(reply[16 * j : 16 * (j + 1)], "little", signed=True)
        if value != poly.get(powers, 0):
            raise ValueError((powers, value, poly.get(powers, 0)))


def certify(poly):
    slices = defaultdict(dict)
    for powers, v in poly.items():
        if v:
            assert sum((powers >> (6 * i)) & 63 for i in range(6)) == 34
            slices[powers & 63][powers] = v
    maximum = 0
    for piece in slices.values():
        count = 0
        while min(piece.values()) < 0:
            if count == 20:
                raise ValueError("negative coefficient after elevation")
            out = defaultdict(int)
            for t in T[1:]:
                for p, v in piece.items():
                    out[p + t] += v
            piece = out
            count += 1
        maximum = max(maximum, count)
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust", type=Path)
    parser.add_argument("--case", type=int, nargs=2)
    args = parser.parse_args()
    cases = [(j // 2, (j + 1) // 2) for j in range(15)]
    if args.case:
        if tuple(args.case) not in cases:
            parser.error("use a square or a pair of adjacent knots from 0 to 7")
        cases = [args.case]
    for left, right in cases:
        poly = translate(clear(left, right))
        if args.rust:
            reply = subprocess.check_output(
                [args.rust.resolve(), "--coefficients", str(left), str(right)]
            )
            compare(poly, reply)
        bad = sum(c < 0 for c in poly.values())
        maximum = certify(poly)
        print(left, right, bad, maximum, sum(poly.values()), flush=True)


if __name__ == "__main__":
    main()
