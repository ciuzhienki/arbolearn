"""Enumerate a two-label comparison from sign counts, with no simulation."""

import sys
from decimal import Decimal as D
from decimal import localcontext
from itertools import product
from math import comb
from typing import NamedTuple

from conditional import binary, corrected, matching, mean, variance_bound

CASES = ((0, 8), (4, 4), (2, 6), (3, 5), (4, 6), (1, 5), (3, 4), (5, 7))
COUNTS = (2, 3, 4, 8, 16, 32)
PENALTIES = tuple(map(D, ("0.25", "1", "4")))
SMOOTH = tuple(map(D, ("0", "0.125", "0.5", "1", "2")))
SAFE = D("0.125")
EPS = D("1e-30")


class Metrics(NamedTuple):
    bias: D
    variance: D
    mse: D
    rmse: D
    probability_mae: D
    error: D
    regret: D
    severe: D
    worst: D


def raw(mu, t):
    return binary(D(0), mu, t)[0]


def estimates(n, t):
    table = {}
    for count in SMOOTH:
        table[count] = [raw(D(2 * k - n) / (n + 2 * count), t) for k in range(n + 1)]
    short = [raw(mean(k, n - 1), t) for k in range(n)]
    table["Jackknife"] = []
    for k, value in enumerate(table[0]):
        deleted = D(0)
        if k:
            deleted += k * short[k - 1]
        if k < n:
            deleted += (n - k) * short[k]
        table["Jackknife"].append(n * value - (n - 1) * deleted / n)
    table["Paired"] = [corrected(k, n, t)[0] for k in range(n + 1)]
    return table


def support(q, n):
    """The success probability is q/8. Generate only possible counts."""
    for k in range(n + 1):
        mass = comb(n, k) * q**k * (8 - q) ** (n - k)
        if mass:
            yield k, mass


def decisions(values, t):
    by_count = {}
    for i, v in enumerate(values):
        for j in range(i + 1):
            entry = (v + values[j]) / 2
            by_count[i, j] = by_count[j, i] = (entry, binary(SAFE, entry, t)[1])
    return by_count


def score(table, law, n, t):
    left, right = law
    truth = (raw(mean(left, 8), t) + raw(mean(right, 8), t)) / 2
    target = binary(SAFE, truth, t)[1]
    bias = scatter = mse = mae = D(0)
    wrong = total = 0
    pairs = product(support(left, n), support(right, n))
    for (i, p), (j, q) in pairs:
        value, probability = table[i, j]
        mass = p * q
        delta = value - truth
        # Weighted central moments avoid subtracting a squared bias from the MSE.
        change = delta - bias
        scatter += change * change * total * mass / (total + mass)
        total += mass
        bias += change * mass / total
        mse += mass * delta * delta
        mae += mass * abs(probability - target)
        if (value > SAFE + EPS) != (truth > SAFE + EPS):
            wrong += mass
    if total != 8 ** (2 * n):
        raise ArithmeticError("incomplete sign law")
    mse /= total
    variance = scatter / total
    if abs(mse - variance - bias * bias) > EPS:
        raise ArithmeticError("inconsistent moments")
    gap = abs(truth - SAFE)
    error = D(wrong) / total
    return Metrics(
        bias,
        variance,
        mse,
        mse.sqrt(),
        mae / total,
        error,
        gap * error,
        error if gap >= SAFE - EPS else D(0),
        gap if wrong else D(0),
    )


def grid(digits):
    result = {}
    with localcontext() as context:
        context.prec = digits
        for t, n in product(PENALTIES, COUNTS):
            panels = {}
            for name, values in estimates(n, t).items():
                table = decisions(values, t)
                panels[name] = [score(table, law, n, t) for law in CASES]
            losses = {a: sum(row.mse for row in panels[a]) / len(CASES) for a in SMOOTH}
            chosen = next(a for a in SMOOTH if losses[a] <= min(losses.values()) + EPS)
            for i, law in enumerate(CASES):
                methods = {
                    "Plain": panels[0][i],
                    "Jackknife": panels["Jackknife"][i],
                    "Smooth": panels[chosen][i],
                    "Paired": panels["Paired"][i],
                }
                row = methods["Paired"]
                if abs(row.bias) > corrected(0, n, t)[1] + EPS:
                    raise ArithmeticError("bias bound failed")
                if row.variance > variance_bound(t, n, 2) + EPS:
                    raise ArithmeticError("variance bound failed")
                result[t, n, *law] = chosen, methods
    return result


def verify(low, high):
    if low.keys() != high.keys():
        raise ArithmeticError("missing inputs")
    for key, (choice, methods) in high.items():
        old, scores = low[key]
        if choice != old:
            raise ArithmeticError(f"changed control at {key}")
        for name, row in methods.items():
            if any(abs(a - b) > EPS for a, b in zip(row, scores[name], strict=True)):
                raise ArithmeticError(f"changed score at {key} for {name}")


def lower_bound(labels, t):
    first, second = matching(t)
    means = [sum(p * raw(x, t) for p, x in law) for law in (first, second)]
    midpoint = sum(means) / 2
    return midpoint, (means[1] - means[0]) / 4 - 1 / (4 * D(labels).sqrt())


def emit(*row):
    print(*(f"{x:.11g}" if isinstance(x, D) else x for x in row), sep="\t")


def main():
    with localcontext() as context:
        context.prec = 90
        data = grid(90)
        verify(grid(60), data)
        if sys.argv[1:] == ["--cells"]:
            emit("t", "n", "left", "right", "count", "method", *Metrics._fields)
            for key, (choice, methods) in data.items():
                for name, row in methods.items():
                    emit(*key, choice, name, *row)
            return
        if sys.argv[1:]:
            raise SystemExit("usage: compare.py [--cells]")
        emit("midpoint", "regret_bound")
        emit(*lower_bound(65536, D(1)))
        emit("control", "metric", "wins", "ties", "losses")
        for control, metric in product(
            ("Plain", "Jackknife", "Smooth"), ("bias", "mse", "regret")
        ):
            deltas = [
                abs(getattr(rows["Paired"], metric))
                - abs(getattr(rows[control], metric))
                for _, rows in data.values()
            ]
            wins = sum(x < -EPS for x in deltas)
            losses = sum(x > EPS for x in deltas)
            emit(control, metric, wins, len(deltas) - wins - losses, losses)
        emit(
            "method",
            "mean_rmse",
            "mean_probability_mae",
            "mean_error",
            "mean_regret",
            "mean_severe",
            "worst",
        )
        for name in ("Plain", "Jackknife", "Smooth", "Paired"):
            rows = [methods[name] for _, methods in data.values()]
            emit(
                name,
                sum(x.rmse for x in rows) / len(rows),
                sum(x.probability_mae for x in rows) / len(rows),
                sum(x.error for x in rows) / len(rows),
                sum(x.regret for x in rows) / len(rows),
                sum(x.severe for x in rows) / len(rows),
                max(x.worst for x in rows),
            )


if __name__ == "__main__":
    main()
