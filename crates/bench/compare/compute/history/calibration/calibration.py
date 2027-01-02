"""Exact finite binary experiments. All likelihood counters use integer masses."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import pairwise, product
from math import lcm
from typing import NamedTuple

SIGNS = (-1, 1)
GAP = Q(1, 4)


def schedules(n):
    if n <= 0 or n % 4:
        raise ValueError("incomplete block")
    return {
        "Flat": (0,) * n,
        "Stable": (1,) * n,
        "Switch": (1,) * (n // 2) + (-1,) * (n // 2),
        "Alternate": (1, -1) * (n // 2),
        "Block": (1, -1, -1, 1) * (n // 4),
    }


class Result(NamedTuple):
    accuracy: Q
    tie: Q
    mse: Q
    coefficient: Q | None = None


class Scores:
    """Integrate signed decisions and the first two moments of integer scores."""

    def __init__(self):
        self.mass = self.margin = self.ties = self.first = self.second = 0

    def vote(self, score, positive, negative):
        total = positive + negative
        advantage = positive - negative
        self.mass += total
        if score:
            self.margin += advantage if score > 0 else -advantage
        else:
            self.ties += total
        self.first += score * advantage
        self.second += score * score * total

    def result(self, mass, mse, coefficient=None):
        if self.mass != mass:
            raise ValueError("incomplete history weights")
        return Result(
            Q(mass + self.margin, 2 * mass), Q(self.ties, mass), mse, coefficient
        )

    def estimate(self, mass, scale, coefficient=None):
        if Q(self.first, mass * scale) != GAP:
            raise ValueError("biased gap estimate")
        return self.result(mass, Q(self.second, mass * scale**2) - GAP**2, coefficient)


def candidates(n):
    sums = range(-n, n + 1, 2)
    points = sorted({Q(u, w) for u in sums for w in sums if w})
    return {
        *points,
        Q(0),
        points[0] - 1,
        points[-1] + 1,
        *((x + y) / 2 for x, y in pairwise(points)),
    }


def fixed(counts, n, coefficient, informed=False):
    tally = Scores()
    a, b = coefficient.as_integer_ratio()
    for (u, w), (pp, pn, np, nn) in counts.items():
        if informed:
            tally.vote(b * u - a * w, pp, np)
        else:
            tally.vote(b * u - a * w, pp + pn, np + nn)
    mass = (2 if informed else 4) * 16**n
    return tally.estimate(mass, n * b, coefficient)


def best(counts, n, informed):
    options = (fixed(counts, n, k, informed) for k in candidates(n))
    return min(options, key=lambda x: (-x.accuracy, abs(x.coefficient), x.coefficient))


def ratio_sum(terms):
    """Group equal denominators before adding rational moments."""
    return sum(Q(num, den) for den, num in terms.items())


def independent(schedule):
    """Sum histories of U and V with the four possible hidden sign pairs."""
    n = len(schedule)
    if n < 2 or not set(schedule) <= {-1, 0, 1}:
        raise ValueError("invalid schedule")
    mass = 4 * 16**n
    scale = lcm(*range(1, n + 1))
    counts = defaultdict(lambda: [0] * 4)
    ridge, leave, predict, exact = (Scores() for _ in range(4))
    belief, savings = Counter(), Counter()

    def visit(t, weights, su, sv, sw, online, causal):
        pp, pn, np, nn = weights
        total = sum(weights)
        if t == n:
            for i, value in enumerate(weights):
                counts[su, sw][i] += value
            plus, minus = pp + pn, np + nn
            ridge.vote(online, plus, minus)
            leave.vote(n * su - sw * sv, plus, minus)
            predict.vote((causal > 0) - (causal < 0), plus, minus)
            exact.vote(plus - minus, plus, minus)
            belief[total] += (plus - minus) ** 2
            return

        f = schedule[t]
        numerator = f * (pp + np - pn - nn)
        beta = Q(numerator, 2 * total)
        savings[4 * total] += numerator**2 * 16 ** (n - t)
        for u, v in product(SIGNS, repeat=2):
            shift = 2 * f * v
            updated = (
                pp * (4 + u + shift),
                pn * (4 + u - shift),
                np * (4 - u + shift),
                nn * (4 - u - shift),
            )
            w = u * v
            visit(
                t + 1,
                updated,
                su + u,
                sv + v,
                sw + w,
                online + u * scale - w * sv * (scale // (t + 1)),
                causal + u - w * beta,
            )

    visit(0, (1, 1, 1, 1), 0, 0, 0, 0, Q(0))
    prior_mse = (n * (1 - GAP**2) - ratio_sum(savings) / mass) / n**2
    optimum_mse = GAP**2 * (mass / ratio_sum(belief) - 1)
    rows = {
        "Ridge": ridge.estimate(mass, n * scale),
        "Zero": fixed(counts, n, Q(0)),
        "Raw": fixed(counts, n, Q(1)),
        "Fixed": best(counts, n, False),
        "Informed": best(counts, n, True),
        "Leave": leave.estimate(mass, n * (n - 1)),
        "Predict": predict.result(mass, prior_mse),
        "Exact": exact.result(mass, optimum_mse),
    }
    for name, row in rows.items():
        if name != "Informed" and (
            row.accuracy > rows["Exact"].accuracy or row.mse < optimum_mse
        ):
            raise ValueError("same-history information bound violated")
    if any(rows[k].mse < prior_mse for k in ("Zero", "Raw", "Fixed", "Ridge")):
        raise ValueError("causal second-moment bound violated")
    return rows


def balanced(schedule, pattern):
    """Randomize W in blocks. Sign symmetry allows fixing both hidden signs."""
    n = len(schedule)
    blocks, tail = divmod(n, len(pattern))
    if tail or set(pattern) != set(SIGNS):
        raise ValueError("invalid design")
    tally = Scores()
    for coins in product(SIGNS, repeat=blocks):
        words = (c * b for c in coins for b in pattern)
        distribution = {0: 1}
        for f, w in zip(schedule, words, strict=True):
            updated = Counter()
            for score, count in distribution.items():
                for u in SIGNS:
                    updated[score + u] += count * (4 + u * (1 + 2 * f * w))
            distribution = updated
        for score, count in distribution.items():
            tally.vote(score, count, 0)
    return tally.estimate(2**blocks * 8**n, n)


def compare(schedule):
    return {
        **independent(schedule),
        "Pair": balanced(schedule, (1, -1)),
        "Four": balanced(schedule, (1, -1, -1, 1)),
    }
