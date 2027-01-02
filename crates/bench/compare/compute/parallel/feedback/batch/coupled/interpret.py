"""Python rank interpreter for the two-role Rust stream. No guide tables."""

from bisect import bisect_right
from fractions import Fraction as F
from itertools import accumulate
from struct import pack, unpack

MASK = 2**64 - 1


def roll(y, n):
    return ((y << n) | (y >> (64 - n))) & MASK


class Stream:
    def __init__(self, seed):
        self.state = []
        for _ in range(4):
            seed = (seed + 0x9E3779B97F4A7C15) & MASK
            x = seed
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
            self.state.append(x ^ (x >> 31))

    def word(self):
        a, b, c, d = self.state
        self.state = (
            a ^ b ^ d,
            a ^ b ^ c,
            a ^ c ^ ((b << 17) & MASK),
            roll(b ^ d, 45),
        )
        return (roll((a + d) & MASK, 23) + a) & MASK

    def rank(self, total):
        if total <= MASK:
            while True:
                high, low = divmod(total * self.word(), 2**64)
                if low >= (2**64) % total:
                    return high
        while True:
            value = (self.word() << 64 | self.word()) % (1 << (total - 1).bit_length())
            if value < total:
                return value

    def bits(self, n):
        value = 0
        while n > 0:
            take = min(n, 64)
            value = (value << take) | (self.word() >> (64 - take))
            n -= take
        return value

    def race(self, first, second):
        a, b = first
        c, d = second
        if a == b:
            return None if c == d else 1
        if c == d:
            return 0
        terms = [(abs(a - b), c), (abs(a - b), d), (abs(c - d), a), (abs(c - d), b)]
        width = max(x.bit_length() + y.bit_length() for x, y in terms)
        while True:
            pos = self.bits(2)
            x, y = terms[pos]
            extra = width - x.bit_length() - y.bit_length()
            if any(self.bits(min(64, extra - j)) for j in range(0, extra, 64)):
                continue
            if self.bits(x.bit_length()) < x and self.bits(y.bit_length()) < y:
                return pos // 2


def plan(case, rng):
    counts, k, lo, hi, _, _ = case
    ends = list(accumulate(counts))
    total = sum(counts)
    terminal = [bisect_right(ends, rng.rank(total)) for _ in range(k)]
    known = list(dict.fromkeys(terminal))
    rest = list(counts)
    for i in known:
        rest[i] = 0
    width = max(4, int(len(rest) ** 0.5))
    mass = [sum(rest[j : j + width]) for j in range(0, len(rest), width)]
    remaining = sum(rest)
    stop = total * lo
    limits = []
    for _ in terminal:
        while hi > lo and remaining:
            cut = rng.rank(stop + remaining * (hi - lo))
            if cut < stop:
                break
            cut = (cut - stop) // (hi - lo)
            j = 0
            while cut >= mass[j]:
                cut -= mass[j]
                j += 1
            i = j * width
            while cut >= rest[i]:
                cut -= rest[i]
                i += 1
            known.append(i)
            mass[j] -= rest[i]
            remaining -= rest[i]
            rest[i] = 0
        limits.append(len(known))
    return known, terminal, limits


def resolve(case, paid, terminal, limits, rng):
    counts, _, lo, hi, m, x = case
    positions = {s: i for i, s in enumerate(paid)}
    tables = []
    for scores in (m, x, [max(a, b) for a, b in zip(m, x, strict=True)]):
        tables.append(list(accumulate(counts[i] * (scores[i] - lo) for i in paid)))
    seen = len(set(terminal))
    base = sum(counts) * lo
    unseen = sum(counts) - sum(counts[i] for i in paid[:seen])
    result = []
    for last, end in zip(terminal, limits, strict=True):
        student = teacher = None
        while True:
            while student is None or teacher is None:
                row = tables[
                    2 if student is None and teacher is None else int(teacher is None)
                ]
                active = row[seen - 1]
                if not active:
                    break
                rank = rng.rank(active + base + unseen * (hi - lo))
                if rank >= active:
                    break
                j = bisect_right(row, rank)
                i = paid[j]
                digit = lo + (rank - (row[j - 1] if j else 0)) // counts[i]
                if student is None and digit < m[i]:
                    student = j
                if teacher is None and digit < x[i]:
                    teacher = j
            if seen == end:
                break
            i = paid[seen]
            if student is None or teacher is None:
                digit = lo + rng.rank(hi - lo)
                if student is None and digit < m[i]:
                    student = seen
                if teacher is None and digit < x[i]:
                    teacher = seen
            unseen -= counts[i]
            seen += 1
        result.append(
            (
                positions[last] if student is None else student,
                positions[last] if teacher is None else teacher,
            )
        )
    return result


def graph(k):
    cut = k - (3 if k % 2 else 0)
    for i in range(0, cut, 2):
        yield i, i + 1, 2
    if cut < k:
        for i in range(3):
            yield cut + i, cut + (i + 1) % 3, 1


def replies(case, paid, pairs, rng):
    _, k, _, _, m, x = case
    for a, b, weight in graph(k):
        first, second = pairs[a], pairs[b]
        slots = [(first[0], second[1]), (second[0], first[1])]
        ratios = [(m[paid[i]] * x[paid[j]], x[paid[i]] * m[paid[j]]) for i, j in slots]
        pos = rng.race(*ratios)
        if pos is None:
            continue
        left, right = ratios[pos]
        i, j = slots[pos]
        if left < right:
            i, j = j, i
        exact = sum(F(abs(p - q), p + q) for p, q in ratios) * F(weight, 2 * k)
        value = (
            weight
            * sum(float(abs(p - q)) / (float(p) + float(q)) for p, q in ratios)
            / (2 * k)
        )
        bits = unpack("<Q", pack("<d", value))[0]
        rounded = F(float(exact))
        yield (
            (i, j, bits),
            float(abs(F(value) - rounded) / rounded),
            float(abs(F(value) - exact) / exact),
        )
