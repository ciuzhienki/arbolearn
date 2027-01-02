"""Replay sampled_means with rational sums and an independent legacy fold."""

import math
import struct
from fractions import Fraction
from functools import cache

MASK = (1 << 64) - 1
STEP = 0x9E3779B97F4A7C15


def rotate(x, n):
    return ((x << n) & MASK) | ((x & MASK) >> (64 - n))


def mix(x):
    x &= MASK
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & MASK
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK
    return x ^ (x >> 31)


def words(seed):
    # The benchmark uses xoshiro256++ initialized by SplitMix64.
    a, b, c, d = (mix(seed + STEP * i) for i in range(1, 5))
    while True:
        yield (rotate(a + d, 23) + a) & MASK
        c ^= a
        d ^= b
        a, b, c, d = a ^ d, b ^ c, c ^ ((b << 17) & MASK), rotate(d, 45)


def tapes(case, slots, n):
    stream = words(0x524F4F54)

    def draw():
        return min(((next(stream) >> 11) + 0.5) / 2**53, math.nextafter(1.0, 0.0))

    for i in range(min((slots + 1) // 2, 16)):
        base = 0.5 + draw()
        big = 2.0 ** (160 + i * 19)
        if case == "fixed":
            xs = [base] * n
        elif case == "binary":
            xs = [float(j < (n // 2 + i) % n) for j in range(n)]
        elif case == "signed":
            xs = [base * (2 * draw() - 1) for _ in range(n)]
        elif case == "range":
            xs = [(big, base / big, -big, base)[j % 4] for j in range(n)]
        elif case == "near":
            xs = [base] * (n - 1) + [base + 1e-12]
        else:
            raise ValueError(case)
        yield xs
        yield xs[::-1]


def survivors(scores, row):
    # Shuffle before the stable cutoff sort. Later permutations cannot
    # change visit counts since the second phase has only complete passes.
    stream = words(mix((71000 + row) ^ 0x0A36AF23B0A5111B))
    slots = list(range(len(scores)))
    for n in range(len(slots), 1, -1):
        product = next(stream) * n
        while product & MASK < (1 << 64) % n:
            product = next(stream) * n
        j = product >> 64
        slots[n - 1], slots[j] = slots[j], slots[n - 1]
    slots.sort(key=scores.__getitem__, reverse=True)
    return set(slots[: (len(slots) + 1) // 2])


def fold(xs):
    mean = 0.0
    for n, x in enumerate(xs, 1):
        mean += (x - mean) / n
    return mean


def bits(x):
    return int.from_bytes(struct.pack(">d", x), "big")


def ordered(x):
    return -bits(-x) if x < 0 else bits(abs(x))


@cache
def replay(mode, case, slots, rounds, roots, legacy):
    bank = list(tapes(case, slots, rounds))
    exact = [float(sum(map(Fraction, xs)) / rounds) for xs in bank]
    first = [fold(xs) for xs in bank] if legacy else exact
    second = [fold(xs + xs) for xs in bank] if legacy else exact
    digest = pairs = flips = wrong = ulps = changes = below = 0
    error = 0.0
    for row in range(roots):
        kept = set()
        if mode == "halving":
            keys = [i % len(bank) for i in range(slots)]
            kept = survivors([first[k] for k in keys], row)
            if legacy:
                truth = [exact[k] for k in keys]
                selected = survivors(truth, row)
                changes += len(kept - selected)
                cutoff = min(truth[i] for i in selected)
                below += sum(truth[i] < cutoff for i in kept)
        for i in range(slots):
            k = i % len(bank)
            n = rounds * (1 + (i in kept))
            mean = (second if i in kept else first)[k]
            wrong += mean != exact[k]
            error = max(error, abs(mean - exact[k]))
            ulps = max(ulps, abs(ordered(mean) - ordered(exact[k])))
            if i % 2 == 0:
                previous = n, mean
            elif previous[0] == n:
                pairs += 1
                flips += mean != previous[1]
            for word in (i, n, bits(mean)):
                digest = ((rotate(digest, 17) * STEP) & MASK) ^ word
    return (wrong, error, ulps, pairs, flips, f"{digest:016x}"), changes, below
