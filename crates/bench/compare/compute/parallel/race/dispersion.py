"""Second moments of one training label. See dispersion.md for the conditioning."""

import itertools
import math
from dataclasses import dataclass

import compare as c
from law import poisson, tilt


@dataclass(frozen=True)
class Target:
    mean: float
    second: float
    residual_square: float
    residual_positive: float

    def errors(self, ideal, prior):
        var = self.second - self.mean**2
        if (
            self.residual_square < -1e-12
            or self.residual_square > self.residual_positive + 1e-12
            or self.residual_positive > 1 + 1e-12
        ):
            raise ValueError("invalid residual")
        if var < -1e-12 or self.second > self.mean + 1e-12:
            raise ValueError("second moment outside the unit interval bounds")
        bias = abs(self.mean - ideal)
        mse = max(0, var) + bias**2
        sample = mse + self.residual_square * prior * (1 - prior)
        return bias, math.sqrt(max(0, var)), math.sqrt(mse), math.sqrt(sample)


def table(p, lengths, factors):
    """factors(k) gives E[W], E[W²], Pr(W=1) on each label. Overruns use the prior."""
    targets = []
    for b in range(len(lengths)):
        left = max(0, 1 - sum(lengths[: b + 1]))
        mean, second, tail, live = p * left, p * p * left, left, left
        for k, mass in enumerate(lengths[: b + 1]):
            if not mass:
                continue
            if k == 0:
                # The prior proposal wins with no evidence. Its label is still random.
                mean += mass * p
                second += mass * p
                continue
            child = targets[b - k]
            (a, aa, a1), (d, dd, d1) = factors(k)
            miss = (1 - p) * (1 - a) + p * (1 - d)
            square = (1 - p) * (1 - 2 * a + aa) + p * (1 - 2 * d + dd)
            mean += mass * (p * d + miss * child.mean)
            second += mass * (
                p * (dd + 2 * (d - dd) * child.mean) + square * child.second
            )
            tail += mass * square * child.residual_square
            live += mass * ((1 - p) * (1 - a1) + p * (1 - d1)) * child.residual_positive
        targets.append(Target(mean, second, tail, live))
    return targets


def packets(case, rate, cap):
    p = case.second
    q, v = case.q

    def products(k):
        ww = (v * v if case.fixed_second else v) ** k
        all_pass = int(v == 1) if case.fixed_second else v**k
        return (q**k, q**k, q**k), (v**k, ww, all_pass)

    def one(q, r, fixed):
        if fixed:
            return math.exp(r * (q - 1))
        return q + (1 - q) * math.exp(-r)

    def single(k):
        assert k == 1
        return tuple(
            (
                one(x, rate, f),
                one(x, 2 * rate, f),
                1 if not rate else int(x == 1) if f else x,
            )
            for x, f in ((q, False), (v, case.fixed_second))
        )

    if cap < 0:
        raise ValueError("negative capacity")
    lengths = [0] * (cap + 1)
    if cap:
        lengths[1] = 1
    return {
        "Batch": table(p, poisson(rate, cap), products),
        "Single": table(p, lengths, single),
    }


def split(case, rate, b):
    if b % 2:
        raise ValueError("the split requires an even budget")
    if not b:
        return Target(case.second, case.second**2, 1, 1)
    x = c.outcomes(case.q[0], b // 2, False)
    y = c.outcomes(case.q[1], b // 2, case.fixed_second)
    atoms = [
        (w * v, tilt(case.prior, (a, d), rate)[1])
        for (a, w), (d, v) in itertools.product(x, y)
    ]
    return Target(
        math.fsum(w * z for w, z in atoms), math.fsum(w * z * z for w, z in atoms), 0, 0
    )


def matrix():
    for case, rate in itertools.product(c.CASES, c.RATES):
        p = case.second
        ideal = tilt(case.prior, case.q, rate)[1]
        full = packets(case, rate, max(c.CAPS))
        for b in c.CAPS:
            for method, hit, _, _, fall, _, actions, _ in c.rows(case, rate, b):
                if method == "Target":
                    continue
                if method == "Prior":
                    target = Target(p, p**2, 1, 1)
                elif method == "Short":
                    target = Target(hit, hit - fall * p * (1 - p), fall, fall)
                elif method == "Split":
                    target = split(case, rate, b)
                else:
                    target = full[method][b]
                if not math.isclose(target.mean, hit, abs_tol=1e-12, rel_tol=1e-12):
                    raise ValueError((method, case, rate, b, target.mean, hit))
                # A sampled residual needs a fresh proposal even for tiny positive mass.
                base = actions - (
                    fall if fall is not None else target.residual_positive
                )
                yield (
                    case.name,
                    rate,
                    b,
                    method,
                    hit,
                    *target.errors(ideal, p),
                    target.residual_positive,
                    base,
                    base + target.residual_positive,
                )


if __name__ == "__main__":
    c.emit(
        (
            "case",
            "rate",
            "B",
            "method",
            "mean",
            "bias",
            "sd",
            "rmse",
            "sampled_rmse",
            "needs_draw",
            "exact_draws",
            "sampled_draws",
        )
    )
    for row in matrix():
        c.emit(row)
