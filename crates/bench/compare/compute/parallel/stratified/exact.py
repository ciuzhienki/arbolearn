"""Compute the moments of all designs by conditioning on each sign count."""

import sys
from functools import cache
from itertools import product
from math import fsum, hypot, sqrt
from typing import NamedTuple

from allocation import EPS, expansion, fixed, halves, level_bound, split

CAPS = (64, 192, 512)
PRICES = (1, 12)
PENALTIES = (0.125, 0.5, 1, 4)
LAWS = {
    "Fair": ((16, 8),),
    "Separate": ((8, 0), (8, 16)),
    "Diffuse": ((8, 4), (8, 12)),
    "Rare": ((1, 0), (15, 10)),
    "Skew": ((9, 1), (5, 7), (2, 15)),
    "Favorable": ((4, 8), (8, 12), (4, 16)),
}
SMOOTH = ("0.125", "0.5", "1", "2", "4")
SAFE = 0.125


class Moments(NamedTuple):
    bias: float
    variance: float

    @property
    def mse(self):
        return self.bias**2 + self.variance


def f(mu, t):
    return (mu + hypot(t, mu) - t) / 2


def target(law, t):
    return fsum(mass * f(q / 8 - 1, t) for mass, q in LAWS[law]) / 16


def binomial(n, q):
    if q == 16:
        return [0.0] * n + [1.0]
    mass = (16 - q) ** n
    total = 16**n
    p = [mass / total]
    for k in range(n):
        mass = mass * (n - k) * q // ((k + 1) * (16 - q))
        p.append(mass / total)
    return p


@cache
def laws(n):
    tables = {q: binomial(n, q) for law in LAWS.values() for _, q in law}
    return [
        [sum(m * tables[q][k] for m, q in law) / 16 for k in range(n + 1)]
        for law in LAWS.values()
    ]


def elevate(row):
    """Average a count table after deleting one uniformly chosen observation."""
    n = len(row)
    return [
        row[0],
        *((k * row[k - 1] + (n - k) * row[k]) / n for k in range(1, n)),
        row[-1],
    ]


def tables(t, limit):
    """Generate the fixed controls and both families of heterogeneous groups."""
    d = 1 / (hypot(1, t) + t)
    plain = paired = half = []
    bonus = 0.0
    peak = 1.0
    for n in range(1, limit + 1):
        old = plain
        plain = [f(2 * k / n - 1, t) for k in range(n + 1)]
        result = {"Plain": plain}
        if n > 1:
            result["Delete"] = [
                n * x - (n - 1) * y for x, y in zip(plain, elevate(old), strict=True)
            ]
            if paired:
                paired = elevate(paired)
            if n % 2 == 0:
                j = n // 2
                peak *= n / (n - 1)
                group = [(2 * k / n - 1 + d) / 2 for k in range(n + 1)]
                group[j] -= d * peak / 2
                result["Power"] = group
                coeffs, offset, _ = expansion(t, j)
                if n == 2:
                    paired = group.copy()
                else:
                    slope = float(coeffs[-1]) / 2
                    paired = [
                        x + slope * 4 * k * (n - k) / (n * (n - 1))
                        for k, x in enumerate(paired)
                    ]
                    paired[j] -= slope * peak
                bonus = float(offset)
            result["Paired"] = [x + bonus for x in paired]
        for count in SMOOTH:
            scale = n + 2 * float(count)
            result[count] = [f((2 * k - n) / scale, t) for k in range(n + 1)]
        if n & (n - 1) == 0:
            if n == 1:
                result["Half"] = plain
            else:
                for _ in range(n // 2):
                    half = elevate(half)
                result["Half"] = [x - y for x, y in zip(plain, half, strict=True)]
            half = plain
        yield n, result


def moments(values, weights):
    mu = fsum(x * w for x, w in zip(values, weights, strict=True))
    var = fsum((x - mu) ** 2 * w for x, w in zip(values, weights, strict=True))
    return mu, var


def library(t, limit):
    result = {}
    for n, rows in tables(t, limit):
        for rule, values in rows.items():
            result[rule, n] = [moments(values, weights) for weights in laws(n)]
    return result


def measure(plan, book, i, truth):
    means = []
    variances = []
    for g in plan.groups:
        mu, var = book[g.rule, g.n][i]
        means.append(g.weight * mu)
        variances.append(g.weight**2 * var / g.labels)
    return Moments(fsum(means) + plan.offset - truth, fsum(variances))


def tune(book, budget, price, truths):
    best, choices = [float("inf")] * (len(truths) + 1), {}
    for (rule, n), rows in book.items():
        if n > budget - price or rule in ("Half", "Power"):
            continue
        count = budget // (price + n)
        mse = [
            (mu - truth) ** 2 + var / count
            for (mu, var), truth in zip(rows, truths, strict=True)
        ]
        mse.append(fsum(mse) / len(truths))
        for i, loss in enumerate(mse):
            if loss < best[i] - EPS:
                best[i] = loss
                choices[i] = fixed(budget, price, rule, n)
    return choices


def grid():
    for t in PENALTIES:
        book = library(t, max(CAPS) - min(PRICES))
        truths = [target(law, t) for law in LAWS]
        for budget, price in product(CAPS, PRICES):
            choices = tune(book, budget, price, truths)
            mix = split(budget, price, t)
            k = len(mix.groups)
            methods = {
                "Split": mix,
                "Equal": fixed(budget, price, "Paired", 2 * k),
                "Halves": halves(budget, price, t),
                "Shared": choices[len(truths)],
            }
            levels = methods["Halves"].groups
            for i, (law, truth) in enumerate(zip(LAWS, truths, strict=True)):
                plans = dict(methods, Local=choices[i])
                scores = {name: measure(p, book, i, truth) for name, p in plans.items()}
                if abs(scores["Split"].bias - scores["Equal"].bias) > EPS:
                    raise ArithmeticError("matched bias failed")
                if abs(scores["Split"].bias) > mix.offset + EPS:
                    raise ArithmeticError("bias bound failed")
                d = 1 / (hypot(t, 1) + t)
                upper = fsum(
                    (g.weight * (1 + d * (g.n // 2 + 1) / 2)) ** 2 / (4 * g.labels)
                    for g in mix.groups
                )
                if scores["Split"].variance > upper + EPS:
                    raise ArithmeticError("group variance failed")
                if any(p.costs(price)[2] > budget for p in plans.values()):
                    raise ArithmeticError("cost overrun")
                if (
                    abs(scores["Halves"].bias)
                    > min(d / 2, 1 / (4 * t * levels[-1].n)) + EPS
                ):
                    raise ArithmeticError("level bias failed")
                for g in levels:
                    if book[g.rule, g.n][i][1] > level_bound(g.n, t) + EPS:
                        raise ArithmeticError("level variance failed")
                yield (budget, price, t, law), plans, scores


def emit(*fields):
    print(*(f"{x:.11g}" if isinstance(x, float) else x for x in fields), sep="\t")


def report(data, cells=False):
    names = tuple(data[0][1])
    if cells:
        emit(
            "cap",
            "price",
            "t",
            "law",
            "name",
            "rule",
            "labels",
            "signs",
            "cost",
            "width",
            "bias",
            "variance",
            "mse",
        )
        for key, plans, scores in data:
            for name, plan in plans.items():
                emit(
                    *key,
                    name,
                    plan.groups[0].rule,
                    *plan.costs(key[1]),
                    *scores[name],
                    scores[name].mse,
                )
        return
    emit("control", "wins", "ties", "losses")
    for name in names[1:]:
        delta = [rows["Split"].mse - rows[name].mse for _, _, rows in data]
        wins = sum(x < -EPS for x in delta)
        losses = sum(x > EPS for x in delta)
        emit(name, wins, len(delta) - wins - losses, losses)
    emit("name", "mean_mse", "rmse", "labels", "signs", "cost", "width")
    for name in names:
        mse = fsum(rows[name].mse for _, _, rows in data) / len(data)
        charges = [plans[name].costs(key[1]) for key, plans, _ in data]
        emit(name, mse, sqrt(mse), *(sum(x) / len(data) for x in zip(*charges)))
    emit("cap", "price", "t", "law", "change_from_equal")
    delta = {key: s["Split"].mse - s["Equal"].mse for key, _, s in data}
    for select in (min, max):
        key = select(delta, key=delta.get)
        emit(*key, delta[key])


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--cells"]):
        raise SystemExit("usage: exact.py [--cells]")
    report(list(grid()), cells=bool(sys.argv[1:]))
