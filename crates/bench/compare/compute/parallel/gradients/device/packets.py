"""Four paid lists, a host oracle and the common input layout for CUDA and C++."""

import math
import random
import sys
from array import array
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "drawset"))

import draw

LOW, HIGH, UNIT = 6_171_993, 45_605_201, 10**9
WIDTH, K, CAP = 362, 4, 64
STRIDE = 3 + 3 * WIDTH + 4 * K * CAP + K
OUTPUT = WIDTH + 1
TOLERANCE = 1e-11


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Packet:
    prior: tuple[int, ...]
    lists: tuple[tuple[int, ...], ...]
    answers: dict[int, tuple[int, int]]

    def check(self):
        n = len(self.prior)
        require(1 <= n <= WIDTH, "legal width")
        require(all(type(i) is int and i > 0 for i in self.prior), "prior")
        require(sum(self.prior) <= 2**53, "prior sum")
        require(len(self.lists) == K and all(self.lists), "four nonempty lists")
        ids = [i for row in self.lists for i in row]
        require(all(type(i) is int and 0 <= i < n for i in ids), "ticket index")
        require(
            set(ids) == self.answers.keys()
            and all(type(i) is int for i in self.answers),
            "paid scores",
        )
        for m, q in self.answers.values():
            require(type(m) is int and LOW <= m <= HIGH, "multiplier")
            require(type(q) is int and -UNIT <= q <= UNIT, "score")

    def student(self):
        z = [
            ((i * 79 + len(self.prior)) % 257 - 128) / 128
            for i in range(len(self.prior))
        ]
        return z, -0.25


def validation(row):
    require((row["low"], row["high"]) == (LOW, HIGH), "score range")
    return Packet(
        tuple(row["prior"]),
        tuple(map(tuple, row["lists"])),
        {int(i): tuple(xs) for i, xs in row["answers"].items()},
    )


def fixture(prior, lists, scores):
    return Packet(
        tuple(prior),
        tuple(map(tuple, lists)),
        {i: (round(math.exp(q / UNIT) * 2**24), q) for i, q in scores.items()},
    )


def synthetic(rng, row):
    shape = row % 3
    if shape == 0:
        p = [1] * WIDTH
    elif shape == 1:
        p = [rng.randrange(1, 1025) for _ in range(WIDTH)]
    else:
        p = [1] * WIDTH
        p[rng.randrange(WIDTH)] = 2 * WIDTH
    plan = draw.plan([x * LOW for x in p], [x * HIGH for x in p], K, rng)
    return fixture(
        p, plan.lists, {i: rng.randrange(-UNIT, UNIT + 1) for i in plan.needs}
    )


def page(index):
    rng = random.Random(673201 + index)
    return [synthetic(rng, i) for i in range(256)]


def stress():
    """Negative mass, forced fallback, all-shared, and endpoints at capacity."""
    lone = ((0,), (1,), (1,), (1,))
    high = {0: UNIT, 1: -UNIT}
    return [
        fixture([1, 50, 1], lone, {0: -UNIT, 1: UNIT}),
        fixture([3, 1], [(0, 1) * 32 + (0,), *lone[1:]], high),
        fixture([1], [(0,)] * 4, {0: 0}),
        fixture([2, 1], [(0,) * 64, *lone[1:]], high),
        fixture([1, 2], [(0,) * 64, *lone[1:]], {0: -UNIT, 1: UNIT}),
        fixture(
            [1] * WIDTH,
            [range(j * 64, (j + 1) * 64) for j in range(4)],
            {j: (j % 3 - 1) * UNIT for j in range(256)},
        ),
    ]


def boundaries():
    for lengths in (
        (64, 64, 64, 64),
        (65, 63, 64, 64),
        (65, 64, 64, 64),
        (253, 1, 1, 1),
    ):
        yield fixture(
            [5, 2, 4, 1],
            [(i,) * n for i, n in enumerate(lengths)],
            {0: UNIT, 1: -UNIT, 2: UNIT // 3, 3: 0},
        )


def fits(packet, pooled):
    counts = map(len, packet.lists)
    return sum(counts) <= K * CAP if pooled else max(counts) <= CAP


def survival(rest):
    """Mean normalized elementary symmetric coefficients, including degree zero."""
    coeff = [1.0]
    for n, f in enumerate(rest, 1):
        coeff.append(0.0)
        for j in range(n, 0, -1):
            coeff[j] = ((n - j) * coeff[j] + j * f * coeff[j - 1]) / n
    return math.fsum(coeff) / len(coeff)


def reference(packet):
    """Evaluate the original dense equations without quadrature or a length cap."""
    packet.check()
    others = list(map(set, packet.lists))
    x = {i: m / HIGH for i, (m, _) in packet.answers.items()}
    q = {i: t / UNIT for i, (_, t) in packet.answers.items()}
    f = {i: (HIGH - m) / (HIGH - LOW) for i, (m, _) in packet.answers.items()}
    target = [0.0] * len(packet.prior)
    scalar = 0.0
    for k, row in enumerate(packet.lists):
        h = set().union(*others[:k], *others[k + 1 :])
        mass = math.fsum(x[i] for i in h)
        c, d = mass / len(h), math.fsum(x[i] * q[i] for i in h) / mass
        raw = [p * (x[i] if i in h else c) for i, p in enumerate(packet.prior)]
        z = math.fsum(raw)
        b = [r / z for r in raw]
        v = math.fsum(t * (q[i] if i in h else d) for i, t in enumerate(b))
        scalar += v / K
        for i, t in enumerate(b):
            target[i] += t / K
        for i, count in Counter(row).items():
            if i in h:
                continue
            rest = list(row)
            rest.remove(i)
            w = count * survival(f[j] for j in rest) / K
            for j, t in enumerate(b):
                target[j] += w * (x[i] - c) * ((i == j) - t)
            scalar += w * (x[i] * (q[i] - v) - c * (d - v))
    logits, value = packet.student()
    denom = math.fsum(map(math.exp, logits))
    updated = [
        l + (t - math.exp(l) / denom) / 16 for l, t in zip(logits, target, strict=True)
    ]
    return target + [scalar], updated + [value + (scalar - value) / 16]


def pack(packet, pooled=False):
    """Tag the first copy of each exclusive action with its full multiplicity."""
    packet.check()
    require(fits(packet, pooled), "dispatch long lists to host")
    n = len(packet.prior)
    z, value = packet.student()
    ids = sorted(packet.answers)
    slot = {i: j for j, i in enumerate(ids)}
    own = [-1] * n
    tags = []
    radix = (K * CAP if pooled else CAP) + 1
    for k, row in enumerate(packet.lists):
        for i in set(row):
            own[i] = k if own[i] == -1 else K
    for k, row in enumerate(packet.lists):
        counts = Counter(row)
        for i in row:
            m = counts.pop(i, 0) if own[i] == k else 0
            tags.append(radix * slot[i] + m)
        if not pooled:
            tags.extend([math.nan] * (CAP - len(row)))
    tags.extend([math.nan] * (K * CAP - len(tags)))
    total = sum(packet.prior)
    for i in ids:
        own[i] += (K + 1) * slot[i]
    x = [packet.answers[i][0] / HIGH for i in ids]
    q = [packet.answers[i][1] / UNIT for i in ids]
    data = array("d", (n, len(ids), value))
    for field in ([p / total for p in packet.prior], own, z):
        data.extend(field)
        data.extend([math.nan] * (WIDTH - n))
    for field in (ids, x, q):
        data.extend(field)
        data.extend([math.nan] * (CAP * K - len(ids)))
    data.extend(map(len, packet.lists))
    data.extend(tags)
    require(len(data) == STRIDE, "prepared layout")
    return data


def legendre(order, x):
    a, b = 0.0, 1.0
    for k in range(1, order + 1):
        a, b = b, ((2 * k - 1) * x * b - (k - 1) * a) / k
    return b, order * (a - x * b) / (1 - x * x)


def recover(data, pooled):
    """Independently decode every position, including tickets with zero correction."""
    require(len(data) == STRIDE, "packed length")
    start = 3 + 3 * WIDTH
    paid = data[start : start + int(data[1])]
    at = STRIDE - K * CAP
    result = []
    for raw in data[at - K : at]:
        n = int(raw)
        radix = K * CAP + 1 if pooled else CAP + 1
        result.append(tuple(int(paid[int(x) // radix]) for x in data[at : at + n]))
        at += n if pooled else CAP
    return tuple(result)


def quadrature(pooled=False):
    data = array("d")
    longest = K * CAP - (K - 1) if pooled else CAP
    for n in range(1, (longest + 1) // 2 + 1):
        for i in range(n):
            x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
            for _ in range(10):
                p, dp = legendre(n, x)
                x -= p / dp
            p, dp = legendre(n, x)
            require(abs(p) < 1e-12 and -1 < x < 1, "quadrature root")
            data.extend(((1 + x) / 2, 1 / ((1 - x * x) * dp**2)))
    return data
