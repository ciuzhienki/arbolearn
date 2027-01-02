"""Integrate the plug-in estimates over independent training triples."""

from collections import defaultdict
from math import comb, fsum

from visibility import HIDDEN, forecasts, population


def fit(high, low, count, number=float):
    a = number(max(0, high - low)) / count
    if not a:
        return number(0), number(0)
    b = number(2 * (high + low) - count) / count
    b = max(a * a, min(a, b))
    return b / a, min(number(1), a * a / b)


def triples(count, rho, q, number=float):
    a = number(rho) * number(q)
    b = a * number(rho)
    high, low, mixed = (1 + 2 * a + b) / 4, (1 - 2 * a + b) / 4, (1 - b) / 2
    masses = defaultdict(lambda: number(0))
    for i in range(count + 1):
        row_mass = comb(count, i) * high**i
        for j in range(count - i + 1):
            k = count - i - j
            weight = row_mass * comb(count - i, j) * low**j * mixed**k
            if weight:
                masses[fit(i, j, count, number)] += weight
    if abs(sum(masses.values()) - 1) > 1e-11:
        raise ValueError("incomplete training distribution")
    return masses


def fitted(masses, test_rho, test_q, number=float):
    rows = population(5, test_rho, test_q)
    truth = [(number(p), number(row[HIDDEN])) for p, row in rows.values()]
    aggregate = fsum if number is float else sum

    def losses():
        for (rho, q), mass in masses.items():
            *_, forecasts_at_five = forecasts(5, rho, q)
            loss = [number(0)] * 4
            for (p, g), row in zip(truth, forecasts_at_five, strict=True):
                for j, forecast in enumerate(row):
                    loss[j] += p * (g - forecast) ** 2
            yield [mass * value / 8 for value in loss]

    return tuple(aggregate(column) for column in zip(*losses(), strict=True))
