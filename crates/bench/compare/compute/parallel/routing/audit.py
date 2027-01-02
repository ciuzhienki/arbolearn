"""Enumerate tiny packets independently of the simulation."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import prod
from typing import NamedTuple

HALF = F(1, 2)


class Label(NamedTuple):
    score: F
    outcomes: tuple[tuple[F, F], ...]  # (return, probability)

    def mean(self):
        return sum(r * p for r, p in self.outcomes)


def coin(q):
    return ((F(0), 1 - q), (F(1), q))


def constant(q):
    return ((q, F(1)),)


def bands(low, high, p=HALF):
    return ((Label(F(0), low), 1 - p), (Label(F(1), high), p))


NOISE = bands(coin(F(3, 8)), constant(HALF))
REVERSE = bands(constant(HALF), coin(F(21, 40)))
SCARCE = bands(coin(F(3, 8)), constant(F(3, 4)), F(1, 64))


def route(labels, budget, rate):
    """Enumerate independent choices of index and outcome at each slot."""
    n = len(labels)
    if n < 1 or budget < 1 or not 0 <= rate * n < 2 * budget:
        raise ValueError("empty packet or unprotected factors")
    current = {((F(1),) * n, 0): F(1)}
    for _ in range(budget):
        nxt = defaultdict(F)
        for (weights, mask), mass in current.items():
            for index, label in enumerate(labels):
                for r, p in label.outcomes:
                    if p:
                        w = list(weights)
                        w[index] *= 1 + rate * n * (r - HALF) / budget
                        nxt[tuple(w), mask | (1 << index)] += mass * p / n
        current = nxt
    return current


def packets(law, budget=4, n=2, rate=2):
    """Types encode strata of distinct continuous labels, not shared samples."""
    for draw in product(law, repeat=n):
        labels = tuple(x for x, _ in draw)
        chance = prod(p for _, p in draw)
        for (weights, mask), mass in route(labels, budget, rate).items():
            yield chance * mass, labels, weights, n - mask.bit_count()


class Audit(NamedTuple):
    normalized: F
    second: F
    pooled: F
    value: F
    empty: F


def exact(law, budget=4, n=2, rate=2):
    chance = x = second = top = norm = value = empty = F(0)
    for p, labels, weights, unused in packets(law, budget, n, rate):
        chance += p
        total = sum(weights)
        mark = sum(a.score * w for a, w in zip(labels, weights))
        reward = sum(a.mean() * w for a, w in zip(labels, weights))
        x += p * mark / total
        second += p * (mark / total) ** 2
        top += p * mark
        norm += p * total
        value += p * reward / total
        empty += p * unused
    if chance != 1 or empty != n * F(n - 1, n) ** budget:
        raise ArithmeticError("packet probabilities or empty proposals")
    return Audit(x, second, top / norm, value, empty)


def coefficients(law, rate, c, alpha, beta):
    """Coefficients of 1/B for mean error and packet variance at fixed n/B=c.

    Supply alpha=exp(x) and beta=exp(2x+c*y) for x=L(q-1/2) and y=L² E[(R-1/2)²].

    Tests also substitute formal rational values for alpha and beta.

    Write g=f-pi(f), A=sum(W*g)/n, D=sum(W)/n-Z, and Z=E_p[alpha].

    To first order the bias is E[A]/Z - E[A D]/Z² and the variance is E[A²]/Z².

    The dropped terms use fourth moments of order B^-2.
    """
    masses = [p * a for (_, p), a in zip(law, alpha, strict=True)]
    z = sum(masses)
    scores = [a.score for a, _ in law]
    x = [rate * (a.mean() - HALF) for a, _ in law]
    tau = sum(w * f for w, f in zip(masses, scores)) / z
    center = sum(w * t for w, t in zip(masses, x)) / z
    bias = variance = cross = F(0)
    for (_, p), t, f, w, b in zip(law, x, scores, masses, beta, strict=True):
        g = f - tau
        bias -= w * g * (t - center) ** 2 / (2 * z) + p * b * g / (c * z**2)
        variance += p * b * g**2 / (c * z**2)
        cross += w * g * t / z
    return bias, variance - cross**2


if __name__ == "__main__":
    print("law", *Audit._fields, "mean_decimal", sep="\t")
    for name, law in (("Noise", NOISE), ("Reverse", REVERSE), ("Scarce", SCARCE)):
        result = exact(law)
        print(name, *result, f"{float(result.normalized):.12g}", sep="\t")
