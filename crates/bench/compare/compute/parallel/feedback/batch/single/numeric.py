"""Generate exact one-list gradients, including the independent ordered contraction."""
# usage: python3 -BS numeric.py DEST [--small]

import argparse
import hashlib
import math
import struct
import sys
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
from statistics import median

from audit import grid, l2, normalized
from estimate import Conditional
from one_check import check

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ordered import kernel, separated

MAX = 2**64 - 1


def word(i):
    token = f"single-listed-v1/{i}".encode()
    return int.from_bytes(hashlib.sha256(token).digest(), "little")


def extras():
    for i in range(30):
        high = (7, 101, 65535, (1 << 32) - 1, MAX)[i % 5]
        low = [1, high - 1, 1 + word(15 * i) % (high - 1)][i // 5 % 3]
        counts = [1 + word(i * 15 + j + 1) % (1 << 57) for j in range(4)]
        scores = [
            F(low + word(i * 15 + j + 5) % (high - low + 1), high) for j in range(8)
        ]
        m, x = scores[:4], scores[4:]
        if i in (3, 15):
            x = m
        elif i in (4, 24):
            x[0] = max(F(low, high), m[0] - F(1, high))
            x[1:] = m[1:]
        yield tuple(F(z, sum(counts)) for z in counts), F(low, high), tuple(m), tuple(x)


def integers(data):
    whole = math.lcm(*(a.denominator for a in data))
    return whole, tuple(int(a * whole) for a in data)


def record(p, s, m, x, order):
    return Conditional(*(tuple(z[i] for i in order) for z in (p, m, x)), s)


def emit(file, tag, total, low, high, counts, student, teacher, exact, ordered):
    check(0 < total * high < 1 << 128 and 0 < low < high <= MAX, "packet bound")
    file.write(total.to_bytes(16, "little"))
    file.write(struct.pack("<QQQQ", low, high, len(counts), tag))
    for entry in zip(counts, student, teacher, exact, ordered, strict=True):
        file.write(struct.pack("<QQQdd", *entry))


def actions(row):
    values = {i: F((-1) ** i * (i + 3), 5) for i in row.index}
    dense = dict(row.rows())
    for transpose in (False, True):
        expected = [
            sum(
                (dense[j][i] if transpose else dense[i][j]) * values[j]
                for j in row.index
            )
            for i in row.index
        ]
        check(expected == row.apply(values, reverse=transpose), "matrix action")
    ratios = {i: row.x[i] / row.m[i] for i in row.index}
    terms = separated(ratios, 2, row.apply)
    # The two-list reference divides by 2, whereas our matrix already
    # integrates the whole probability of the ordered pair.
    direct = row.gradient(kernel)
    check(tuple(2 * terms[i] for i in row.index) == direct, "finite separation")
    return row.gradient(), direct


def evaluate(case, file):
    p, s, m, x = case
    u, pi = normalized(p, m), normalized(p, x)
    n = len(p)
    labels = range(n)
    truth = [a - b for a, b in zip(u, pi, strict=True)]
    total, counts = integers(p)
    high, scores = integers((s, *m, *x))
    low, *scores = scores
    dropped = [F(0)] * n
    means = [[F(0)] * n for _ in range(2)]
    errors = [F(0)] * 2
    seen = 0
    mass = F(0)
    for d in range(1, n + 1):
        for order in permutations(labels, d):
            row = record(*case, order)
            mass += row.probability
            exact, ordered = actions(row)
            omitted = row.gradient(lambda a, b: kernel(a, b, correct=False))
            for k, i in enumerate(order):
                dropped[i] += row.probability * omitted[k]
            for role, values in enumerate((exact, ordered)):
                check(sum(values) == 0, "sum")
                if u == pi:
                    check(not any(values), "agreement")
                vector = [F(0)] * n
                for k, i in enumerate(order):
                    means[role][i] += row.probability * values[k]
                    vector[i] = values[k]
                errors[role] += row.probability * l2(vector, truth)
            emit(
                file,
                0,
                total,
                low,
                high,
                [counts[i] for i in order],
                [scores[i] for i in order],
                [scores[n + i] for i in order],
                exact,
                ordered,
            )
            seen += 1
    check(means[0] == means[1] == truth and mass == 1, "unconditional law")
    moment = sum(
        2
        * u[i]
        * pi[j]
        * ((m[i] * x[j] - m[j] * x[i]) / (m[i] * x[j] + m[j] * x[i])) ** 2
        for i in labels
        for j in labels
    )
    for risk, scale in zip(errors, (1, F(65, 64) ** 2), strict=True):
        check(
            risk + sum(z * z for z in truth) <= scale * (2 + 1 / (1 - s)) * moment,
            "moment",
        )
    return (
        seen,
        tuple(errors),
        max(abs(a - b) for a, b in zip(truth, dropped, strict=True)),
    )


def stress():
    # Close to the upper integer boundary and the ratio boundary at one.
    for high in [7, 1 << 32, (1 << 53) + 1, (1 << 63) + 1, MAX - 1, MAX]:
        for counts in ((2, 3), (1, MAX - 1), (MAX - 1, 1), (1, 2, 3), (MAX - 3, 1, 1)):
            n = len(counts)
            m = [high if i % 2 else high - 1 for i in range(n)]
            x = [high - 1 if i % 2 else high for i in range(n)]
            for lo in (1, high - 1):
                for a, b in ((m, x), (x, m)):
                    yield 1, sum(counts), lo, high, counts, a, b
    # Nearly identical cross products, absolute score differences one.
    for h in (1 << 32, 1 << 53, 1 << 63, MAX):
        for count in (2, 1 << 60):
            yield 1, 2 * count, 1, h, (count, count), (h - 1, h), (h - 2, h - 1)
            yield 1, 2 * count, h - 2, h, (count, count), (h - 1, h), (h - 2, h - 1)
    # Mixed scales, long runs of scored zero increments, wide indices.
    for n in (3, 5, 9, 17, 33):
        counts = [1] * (n - 1) + [MAX - n]
        for lo in (1, MAX - 2):
            t = (lo + MAX) // 2
            m = [(lo, t, MAX)[i % 3] for i in range(n)]
            x = [(MAX, lo, t, lo)[i % 4] for i in range(n)]
            for q in (counts, counts[::-1]):
                for a, b in ((m, x), (x, m)):
                    yield 2, sum(counts), lo, MAX, q, a, b
    for e in (5, 21, 42, 62):
        h = 1 << e
        counts = (1, 3, 7, 1)
        # The central close pair has a third, distant reference ratio.
        yield 2, sum(counts), 1, MAX, counts, (4, h, h + 1, 2), (5, h - 1, h, 1)
        yield 2, sum(counts) + 19, 1, MAX, counts, (4, h, h + 1, 2), (5, h - 1, h, 1)


def challenge(file):
    count = 0
    for tag, total, lo, hi, p, m, x in stress():
        row = Conditional(
            [F(c, total) for c in p],
            [F(a, hi) for a in m],
            [F(a, hi) for a in x],
            F(lo, hi),
        )
        answers = actions(row)
        emit(file, tag, total, lo, hi, p, m, x, *answers)
        count += 1
    return count


def run(file, small):
    witness = None
    for group, cases in (("reused", grid()), ("extra", extras())):
        ratios = []
        count = seen = bad = 0
        for case in cases:
            rows, (original, ordered), error = evaluate(case, file)
            count += 1
            if error:
                bad += 1
                if witness is None:
                    witness = case, error
                    print("biased", case, error, flush=True)
            if original:
                ratios.append(ordered / original)
            seen += rows
            if not count % 500:
                print("checked", count, seen, flush=True)
            if small and count == 12:
                break
        print(
            group,
            count,
            seen,
            bad,
            len(ratios),
            sum(y < 1 for y in ratios),
            sum(y > 1 for y in ratios),
            *[float(f(ratios)) for f in (min, median, max)],
            flush=True,
        )
    check(witness is not None, "missing residual negative control")
    print("stress", challenge(file), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--small", action="store_true")
    args = cli.parse_args()
    with args.dest.open("xb") as file:
        run(file, args.small)
