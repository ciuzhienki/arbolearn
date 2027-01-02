"""Independent integer intervals and exact adjacent-float probabilities."""
# usage: python3 -BS floats.py DEST [--check STREAM]

import argparse
import hashlib
import math
import struct
import sys
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from itertools import accumulate
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interpret import Stream
from joint import check
from sparse import sign

MIN = math.ulp(0.0)
MAX = sys.float_info.max


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def integer(number):
    check(number.denominator == 1, number)
    return number.numerator


def grid():
    # Both classes use the same unit in the split case.
    yield 0, (1.0,)
    yield 1, ()
    yield 1, (-0.0, 0.0, 1.0, -1.0)
    yield 1, (1.0, math.inf, 0.0)
    yield 3, (math.nan,)
    yield 1, (1.0, 0.5, -MAX, -MAX)
    yield 1, (MAX, MIN)
    yield 2, (MAX, MAX - math.ulp(MAX), MIN)
    yield 2, (MIN, MIN, MIN)
    yield 3, (MIN, MIN, MIN, MIN, MIN, MIN, MIN)
    yield 2, (sys.float_info.min, MIN, sys.float_info.min - MIN)
    yield 3, (2.0, -4.0, -2.0, 4.0, 0.0, 3.0, -3.0, 0.0)
    yield 2, (-7.0, 1.0, -1.0, 3.0, 1.0, -1.0)
    yield 2, (6.0, 1.0, 2.0, 3.0)
    yield 1, (1.0, 2**-54, 2**-56)
    yield 3, (1.0, 1.0, -MAX, 1.0, 1.0, -MIN)
    yield 2, (1.0, math.nextafter(1.0, 0.0), 2.0**-53)
    yield 2, (MAX, -MAX, MIN, -MIN)
    for gap in (
        1,
        51,
        52,
        53,
        63,
        64,
        65,
        71,
        72,
        73,
        74,
        75,
        76,
        124,
        128,
        512,
        1023,
        1074,
    ):
        low = math.ldexp(1.0, -gap)
        yield 3, (1.0, -1.0, low, low, low, -low, -low, low, -low, 0.0)
        yield 2, (1.0, -1.0, low, -low, 0.5, 0.25, -low, -low)
    for n in range(3, 15):
        yield n // 2, (1.0,) * n
        yield n // 2, tuple((-1.0) ** j * (j + 1) for j in range(n))


def jobs():
    for h, values in grid():
        for split in (False, True):
            for seed in range(32):
                yield seed, h, split, values
    for n, h in ((32, 6), (255, 4), (1024, 255), (4096, 64), (65536, 4096)):
        for shape in range(3):
            stream = Stream(n + shape)
            values = []
            for _ in range(n):
                word = stream.word()
                if shape == 0:
                    values.append((word % 31) - 15.0)
                else:
                    limit = 62 if shape == 1 else 2022
                    values.append(math.ldexp(word / 2**63 - 1, 900 - word % limit))
            for split in (False, True):
                yield n + shape, h, split, tuple(values)


def rank(stream, n, stats):
    words = (n.bit_length() + 63) // 64
    while True:
        value = sum(stream.word() << (64 * j) for j in range(words))
        stats["words"] += words
        value &= (1 << n.bit_length()) - 1
        if value < n:
            return value


def bracket(value, h, unit):
    if value > MAX:
        return None
    lower = upper = float(value)
    if lower > value:
        lower = math.nextafter(lower, 0.0)
    if upper < value:
        upper = math.nextafter(upper, math.inf)
    if lower == upper:
        return lower, upper, 0, 1
    width = integer((F(upper) - F(lower)) * h / unit)
    chance = integer((value - F(lower)) * h / unit)
    check(0 < chance < width, (value, lower, upper))
    check(
        (F(lower) * (width - chance) + F(upper) * chance) / width == value,
        "rounding mean",
    )
    return lower, upper, chance, width


def strategy(values, h, split, stats):
    if not h or not all(map(math.isfinite, values)):
        return None
    nonzero = [x for x in values if x]
    if len(nonzero) <= h:
        return False, []
    units = [max(math.frexp(x)[1] - 53, -1074) for x in nonzero]
    unit = F(2) ** min(units)
    big = max(units) - min(units) + 53 + (len(nonzero) - 1).bit_length() > 128
    plans = []
    for side in (1, -1) if split else (0,):
        weights = {
            j: integer(F(abs(x)) / unit)
            for j, x in enumerate(values)
            if x and (not side or x * side > 0)
        }
        if len(weights) <= h:
            continue
        left, slots = sum(weights.values()), h
        moment = 0
        for y in sorted(weights.values(), reverse=True):
            if y * slots < left:
                break
            moment += y**2
            left -= y
            slots -= 1
        chosen = [(j, v) for j, v in weights.items() if v * slots < left]
        ends = list(accumulate(v * slots for _, v in chosen))
        check(ends[-1] == slots * left, "interval mass")
        target = F(left, slots)
        if len(values) <= 16:
            exact, _ = sign([F(v) for v in weights.values()], h)
            check(moment + slots * target**2 == exact, "sign optimum")
        for _, v in chosen:
            check(0 < v * slots < left and F(v * slots, left) * target == v, "coverage")
        levels = bracket(target * unit, slots, unit)
        if levels is None:
            return None
        if levels[2]:
            stats["fractional"] += 1
        plans.append((slots, left, chosen, ends, levels))
    return big, plans


def replay(seed, h, split, inputs, stats, *, original=False):
    values = list(inputs)
    stream = Stream(seed)
    code = 2
    decision = strategy(values, h, split, stats)
    if decision is not None:
        big, plans = decision
        code = int(big)
        heads = []
        if plans and not original:
            heads = [stream.word() for _ in range(2 if split else 1)]
            stats["words"] += len(heads)
        for slots, left, light, ends, (low, high, p, n) in plans:
            start = rank(stream, left, stats)
            if heads:
                head = heads[int(split and values[light[0][0]] < 0)]
                start = (head * left + start) // 2**64
            up = p and rank(stream, n, stats) < p
            selected = {bisect_right(ends, start + j * left) for j in range(slots)}
            check(len(selected) == slots, "support")
            for j, (i, _) in enumerate(light):
                values[i] = (
                    math.copysign(high if up else low, values[i])
                    if j in selected
                    else 0.0
                )
    stats[("short", "wide", "rejected")[code]] += 1
    data = [code, *stream.state, *map(bits, values)]
    return struct.pack(f"<{len(data)}Q", *data)


def generate(folder):
    folder.mkdir(parents=True)
    stats = Counter()
    with (
        (folder / "jobs").open("w") as inputs,
        (folder / "expected").open("wb") as expected,
    ):
        for seed, h, split, values in jobs():
            stats["packets"] += 1
            stats["coordinates"] += len(values)
            print(seed, h, int(split), *map(bits, values), file=inputs)
            expected.write(replay(seed, h, split, values, stats))
    for name, n in stats.items():
        print(name, n)
    for name in ("jobs", "expected"):
        print(name, hashlib.sha256((folder / name).read_bytes()).hexdigest())


def compare(folder, other):
    with (folder / "expected").open("rb") as ref, other.open("rb") as got:
        for j, (seed, h, split, values) in enumerate(jobs()):
            count = 8 * (len(values) + 5)
            a, b = ref.read(count), got.read(count)
            check(
                len(a) == len(b) == count and a == b, (j, seed, h, split, len(values))
            )
        check(not ref.read(1) and not got.read(1), "trailing bytes")
        print(j + 1, "replays", ref.tell(), "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", type=Path)
    opts = cli.parse_args()
    if opts.check is None:
        generate(opts.folder)
    else:
        compare(opts.folder, opts.check)
