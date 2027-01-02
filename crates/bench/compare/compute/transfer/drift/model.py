"""Independent forward scoring of all report paths under a fitted policy."""

import math
import sys
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from replay import Draw, require

SCHEDULES = {
    "stable": (80,) * 8,
    "sudden": (80,) * 4 + (20,) * 4,
    "gradual": tuple(range(85, 14, -10)),
    "return": (70, 70, 20, 20, 20, 85, 85, 85),
    "noisy": (70, 70, 20, 20, 20, 85, 85, 85),
}
WINDOWS = (4, 8, 16, 24, 32)
DECAY = (0.5, 0.75, 0.875, 0.9375, 0.96875)
LOOKBACK = (1, 2, 3, 4, 7)
LIMITS = (32, 48, 64, 80, 96, 128, 160, 192)
GRID = {
    "static": (2, 3, 4, 5, 6),
    "window": WINDOWS,
    "decay": DECAY,
    "adaptive": LOOKBACK,
}
BUDGETS = (128, 256)


def share(probability):
    return min(6, max(2, math.floor(8 * probability + 0.5)))


def trailing(bits):
    return tuple(
        (1 + sum(bits[-k:])) / (2 + len(bits[-k:])) if bits else 0.8 for k in WINDOWS
    )


def allocation(bits, losses):
    weights = tuple(map(share, trailing(bits)))
    fading = []
    for rate in DECAY:
        # Recover the weighted counts from ages instead of maintaining a recurrence.
        y = math.fsum(rate**j for j, b in enumerate(reversed(bits)) if b)
        z = math.fsum(rate**j for j, b in enumerate(reversed(bits)) if not b)
        fading.append(share((1 + y) / (2 + y + z)) if bits else 6)
    choose = []
    for n in LOOKBACK:
        errors = [math.fsum(x[i] for x in losses[-n:]) for i in range(5)]
        choose.append(max(i for i, x in enumerate(errors) if x <= min(errors) + 1e-12))
    history = share((sum(bits) + 1) / (len(bits) + 2)) if bits else 6
    return (*weights, *fading, *(weights[k] for k in choose), *choose, history)


def observations(rng, p, q, accuracy):
    for _ in range(8):
        x = int(rng(100) < p)
        g = int(rng(100) < q)
        cues = 0
        for _ in range(3):
            cues = 2 * cues + (x ^ (rng(100) >= accuracy))
        yield x, cues, g


def payment(x, c, g, reports):
    previous = None
    score = 0
    for t, r in enumerate(reports):
        votes = 2 * (c >> (3 - t)).bit_count()
        guess = g if votes == t else int(votes > t)
        score += (
            6 * (guess == r) + 2 * (x == r) - (previous is not None and previous != r)
        )
        previous = r
    return score


def paths(x, c):
    for reports in product((0, 1), repeat=4):
        a, b, d, e = reports
        i = 2 + x * 4 + 2 * (c >> 2) + a
        j = 10 + x * 16 + 4 * (c >> 1) + a * 2 + b
        k = 42 + x * 64 + 8 * c + 4 * a + 2 * b + d
        yield a, i, j, k, b, d, e, payment(x, c, 0, reports), payment(x, c, 1, reports)


PATHS = {(x, c): tuple(paths(x, c)) for x in range(2) for c in range(8)}


@lru_cache(maxsize=100_000)
def action(x, t, c, previous, n, g, correct, plan):
    """Optimize on the observed model with compressed sufficient state."""
    votes = 2 * c.bit_count()
    guess = (1 + g) / (2 + n) if votes == t else float(votes > t)
    one = (1 + correct) / (2 + 3 * n)
    if not x:
        one = 1 - one
    scores = []
    for report in range(2):
        match = guess if report else 1 - guess
        val = 6 * match + 2 * (report == x) - (previous != report and t > 0)
        if plan and t < 3:
            for cue, chance in enumerate((1 - one, one)):
                val += (
                    chance
                    * action(x, t + 1, 2 * c + cue, report, n, g, correct, plan)[1]
                )
        scores.append(val)
    best = int(scores[1] > scores[0] + 1e-12)
    return best, scores[best]


def fixed_paths(x, c, counts):
    result = []
    for plan in (False, True):
        reports = []
        for t in range(4):
            previous = reports[-1] if reports else 0
            reports.append(action(x, t, c >> (3 - t), previous, *counts, plan)[0])
        result.append((payment(x, c, 0, reports), payment(x, c, 1, reports)))
    return result


def score(votes, counts, events, p, q, acc):
    """Accumulate integer probability numerators and divide only once."""
    samples = Counter(events)
    truth = [0] * 6
    logged = [0] * 6
    pair = [(8 - v, v) for v in votes]
    for (x, c), rows in PATHS.items():
        right = c.bit_count() if x else 3 - c.bit_count()
        weight = (p if x else 100 - p) * acc**right * (100 - acc) ** (3 - right)
        total = [[0, 0] for _ in range(2)]
        for a, i, j, k, b, d, e, u, v in rows:
            mass = pair[i][b] * pair[j][d] * pair[k][e]
            total[a][0] += mass * u
            total[a][1] += mass * v
        outcomes = [(x * 2 + i, u, v) for i, (u, v) in enumerate(total)]
        outcomes.extend(
            (4 + i, 512 * u, 512 * v)
            for i, (u, v) in enumerate(fixed_paths(x, c, counts))
        )
        for key, u, v in outcomes:
            truth[key] += weight * ((100 - q) * u + q * v)
            logged[key] += samples[x, c, 0] * u + samples[x, c, 1] * v
    full = tuple(v / (100**5 * 32 * 512) for v in truth)
    observed = tuple(v / (8 * 32 * 512) for v in logged)
    return full, observed


class Batch(NamedTuple):
    forecast: tuple
    visits: tuple
    law: tuple
    observed: tuple

    def choices(self):
        return {
            "static": GRID["static"],
            "window": self.forecast[:5],
            "decay": self.forecast[5:10],
            "adaptive": self.forecast[10:15],
        }

    def values(self, budget, validation=False):
        a, b, c, d, greedy, plan = self.observed if validation else self.law
        left, right = self.visits

        def value(k):
            i = budget * (8 - k) // 8
            j = budget * k // 8
            return a + c + (b - a) * left[i] / i + (d - c) * right[j] / j

        return {**{k: value(k) for k in range(2, 7)}, "greedy": greedy, "plan": plan}


def votes(values):
    result = dict(zip(LIMITS, values, strict=True))
    n = y = 0
    for k, v in result.items():
        require(0 <= v - y <= k - n, "inconsistent search prefixes")
        n, y = k, v
    return result


def series(seed, name, read):
    rng = Draw(seed)
    q = 75 if seed % 2 == 0 else 25
    acc = 65 if name == "noisy" else 75
    bits = []
    losses = []
    guesses = correct = 0
    for t, p in enumerate(SCHEDULES[name]):
        row = read().decode("ascii").removesuffix("\n").split("\t")
        counts = (len(bits), guesses, correct)
        require(
            len(row) == 41 and row[:6] == [str(seed), name, str(t), *map(str, counts)],
            "batch or history",
        )
        forecasts = allocation(bits, losses)
        require(
            "".join(row[6:10]) == "".join(map(str, forecasts)) and row[10] == "4800",
            "forecast or cost",
        )
        require(
            len(row[11]) == 168 and set(row[11]) <= set("012345678"), "suffix policies"
        )
        later = (0, 0, *map(int, row[11]))
        roots = (votes(map(int, row[12:20])), votes(map(int, row[20:28])))
        events = tuple(observations(rng, p, q, acc))
        tag = bytes((x << 4) | (cue << 1) | (g == x) for x, cue, g in events)
        require(row[28] == tag.hex(), "logging observations")
        truth, logged = score(later, counts, events, p, q, acc)
        require(
            all(
                abs(float(val) - target) < 1e-12
                for val, target in zip(row[29:], truth + logged, strict=True)
            ),
            "exact scores",
        )
        yield Batch(forecasts, roots, truth, logged)
        if t < 7:
            losses.append(
                tuple(
                    math.fsum((pred - x) ** 2 for x, _, _ in events)
                    for pred in trailing(bits)
                )
            )
            for x, cue, g in events:
                bits.append(x)
                guesses += g
                correct += (cue if x else cue ^ 7).bit_count()
