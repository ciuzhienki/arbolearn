"""Audit moments and compute probabilities using complete paths and integer weights."""

import struct
import sys
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
DRIFT = HERE.parent / "drift"
sys.path.insert(1, str(DRIFT))
from model import PATHS, SCHEDULES, Draw, action, observations, require

NAMES = [
    "mixed",
    "mode",
    "mean",
    "front",
    "later",
    "final",
    "random",
    "aligned",
    "cross",
    "immediate",
    "fixed",
    "wide",
    "greedy",
    "plan",
]
KEYS = tuple(
    (t, x, c, r)
    for t in range(4)
    for x, c, r in product(range(2), range(1 << t), range(1 << t))
)
INDEX = {key: i for i, key in enumerate(KEYS)}
METHODS = [
    "mean",
    "mode",
    "random",
    "immediate",
    "wide",
    "fixed",
    "mixed",
    "front",
    "later",
    "final",
]
FIELDS = struct.Struct(">B7h")
STEPS = (5120, 5120, 3008, 5120, 5120, 2304)


def best(n, y, left, right):
    return int(y > 0 and (y == n or right * (n - y) > left * y))


@lru_cache(maxsize=2048)
def direct(counts):
    return tuple(
        tuple(action(x, t, c, r & 1, *counts, plan)[0] for t, x, c, r in KEYS)
        for plan in (False, True)
    )


def readouts(raw, n, greedy, plan):
    require(len(raw) == 170, "key count")
    columns = []
    absent = []
    for k, (votes, a, b, first, random, aligned, fixed, wide) in enumerate(raw):
        t, x, c, r = KEYS[k]
        cap = n if t else 64
        horizon = 4 - t
        require(0 <= votes <= cap, "visits")
        for amount, total in ((votes, b), (cap - votes, a)):
            require(-amount * horizon <= total <= 8 * amount * horizon, "moment")
        for delta, depth in (
            (first, 1),
            (random, horizon),
            (aligned, horizon),
            (fixed, horizon),
            (wide, 2 * horizon - 1),
        ):
            require(abs(delta) <= 9 * depth * (cap // 2), "paired contrast")
        perturbation = random - first
        require(abs(perturbation) <= cap // 2 and perturbation % 2 == 0, "switch cost")
        mean = best(cap, votes, a, b)
        freq = votes * 64 // cap
        unseen = False
        if t == 3:
            yes = int(c.bit_count() >= 2)
            left, right = (
                6 * (s == yes) + 2 * (s == x) - (s != (r & 1)) for s in (0, 1)
            )
            require((a, b) == (left * (cap - votes), right * votes), "terminal totals")
            require(
                first
                == random
                == aligned
                == fixed
                == wide
                == (right - left) * (cap // 2),
                "known final payoff",
            )
            unseen = votes == (1 - yes) * cap
            require(unseen == (mean != yes), "coverage")
        absent.append(unseen)
        columns.append(
            (
                freq,
                64 * int(2 * votes > cap),
                64 * mean,
                64 * mean if not t else freq,
                64 * mean if t else freq,
                64 * mean if t == 3 else freq,
                64 * int(random > 0),
                64 * int(aligned > 0),
                64 * int((aligned if t else random) > 0),
                64 * int(first > 0),
                64 * int(fixed > 0),
                64 * int(wide > 0),
                64 * greedy[k],
                64 * plan[k],
            )
        )
    return tuple(zip(*columns, strict=True)), absent


def path_indices(x, c, rows):
    for first, i, j, k, a, b, d, u, v in rows:
        moves = x, i, j, k
        s = tuple(
            m if r else m + 170 for m, r in zip(moves, (first, a, b, d), strict=True)
        )
        yield (*s, u, v, k if d != (c.bit_count() >= 2) else -1)


PATH_KEYS = {key: tuple(path_indices(*key, items)) for key, items in PATHS.items()}


@lru_cache
def exact(p, q, cue):
    rows = []
    for (x, c), items in PATH_KEYS.items():
        right = (c if x else c ^ 7).bit_count()
        w = (p if x else 100 - p) * cue**right * (100 - cue) ** (3 - right)
        rows.append((items, w * (100 - q), w * q))
    return 100**5, rows


def realized(events):
    counts = Counter(events)
    return 8, [
        (PATH_KEYS[x, c], counts[x, c, 0], counts[x, c, 1])
        for x, c in sorted({(x, c) for x, c, _ in events})
    ]


def integrate(measure, votes, absent):
    denominator, rows = measure
    total = mistakes = misses = 0
    probs = votes + tuple(64 - v for v in votes)
    for paths, zero, one in rows:
        for i, j, k, l, a, b, bad in paths:
            mass = probs[i] * probs[j] * probs[k] * probs[l]
            if mass:
                total += mass * (zero * a + one * b)
                if bad >= 0:
                    w = mass * (zero + one)
                    mistakes += w
                    if absent is not None and absent[bad]:
                        misses += w
    scale = denominator * 64**4
    return total / (scale * 32), mistakes / scale, misses / scale


def verify_row(row, level, counts, measure):
    col = 13 + level * 43
    raw = tuple(FIELDS.iter_unpack(bytes.fromhex(row[col])))
    rules, absent = readouts(raw, 8 << level, *direct(counts))
    scores = {}
    for j, (name, votes) in enumerate(zip(NAMES, rules, strict=True)):
        start = col + 1 + j * 3
        expected = integrate(measure, votes, absent if j < 6 else None)
        require(
            all(
                abs(a - float(v)) < 1e-12
                for a, v in zip(expected, row[start : start + 3], strict=True)
            ),
            f"score {name}",
        )
        scores[name] = expected
    return scores, raw


def paired_prefix(k, left, right):
    """A common tape adds four worlds. Aligned may change earlier returns too."""
    t, x, c, r = KEYS[k]
    offset = -6 + 4 * x - 2 + 2 * (r & 1) - 1
    for index, n in ((3, 4), (7, 4 * (7 - 2 * t))):
        ones, rem = divmod(right[index] - left[index] - n * offset, 12)
        require(rem == 0 and 0 <= ones <= n, "paired prefix")
        if 2 * c.bit_count() != t:
            require(ones == n * int(2 * c.bit_count() > t), "public guess")
    differences = right[4] - left[4] - (right[3] - left[3])
    require(abs(differences) <= 4 and differences % 2 == 0, "paired switch prefix")
    require(abs(right[6] - left[6]) <= 4 * 9 * (4 - t), "fixed prefix")


def consistent(lo, hi):
    require(
        all(
            a[:5] == b[:5] and a[6:] == b[6:]
            for a, b in zip(lo[:2], hi[:2], strict=True)
        ),
        "shared openings",
    )
    for k, (x, y) in enumerate(zip(lo[2:], hi[2:], strict=True), 2):
        paired_prefix(k, x, y)
        d = y[0] - x[0]
        require(0 <= d <= 8, "prefix")
        t = 4 - KEYS[k][0]
        for n, u, v in ((8 - d, x[1], y[1]), (d, x[2], y[2])):
            require(-t * n <= v - u <= 8 * t * n, "prefix totals")


def series(seed, law, blind, read, every=False):
    rng = Draw(seed)
    q = 25 if seed % 2 else 75
    cue = 65 if law == "noisy" else 75
    n = ones = correct = 0
    if every:
        from worlds import Paired

        paired = Paired(seed)
    for t, p in enumerate(SCHEDULES[law]):
        row = read().decode("ascii").removesuffix("\n").split("\t")
        counts = n, ones, correct
        require(
            len(row) == 99 and row[:6] == [str(seed), law, str(t), *map(str, counts)],
            "batch",
        )
        require(tuple(map(int, row[7:13])) == STEPS, "transition budget")
        events = tuple(observations(rng, p, q, cue))
        require(
            row[6] == bytes((x << 4) | (c << 1) | (g == x) for x, c, g in events).hex(),
            "logging",
        )
        measure = exact(p, q, cue) if blind else realized(events)
        values, raw = zip(
            *(verify_row(row, i, counts, measure) for i in (0, 1)), strict=True
        )
        consistent(*raw)
        if every:
            paired.audit(counts, raw, direct(counts)[0])
        yield values
        if t < 7:
            for x, c, g in events:
                n += 1
                ones += g
                correct += (c if x else c ^ 7).bit_count()
