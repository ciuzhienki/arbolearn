"""Independent moments of a Poisson packet with a separate proposal limit."""

import csv
import sys
from dataclasses import dataclass
from decimal import Decimal
from math import exp, fsum, sqrt
from pathlib import Path

CASES = {
    "Even": (1 / 2, 1 / 4, 3 / 4, False),
    "Rare": (1 / 64, 3 / 8, 7 / 8, False),
    "Low": (1 / 2, 1 / 16, 3 / 16, False),
    "Noise": (1 / 2, 3 / 8, 1 / 2, True),
    "Tied": (1 / 2, 1 / 2, 1 / 2, True),
}


@dataclass
class State:
    mean: float
    second: float  # exact prior on both terminal branches
    zero: float  # E[F^2 1{zero}]
    over: float  # E[F^2 1{overrun or forced last label}]
    two: float  # same, divided by min(2, unused)
    rest: float  # same, divided by unused
    both: float  # E[F^2 / unused]
    rows: float
    planned: float  # positive proposals and any zero, before padding
    fallback: float  # probability of a positive residual on overrun


def laws(case, rate, b):
    p, q, r, constant = CASES[case]
    pmf = [exp(-rate)]
    branches = []
    # The omitted Poisson tail past 256 is below 1e-200 for rates up to 16.
    for k in range(1, 257):
        pmf.append(pmf[-1] * rate / k)
        if k > b:
            continue
        yes = p * r**k
        yes2 = p * r ** (2 * k) if constant else yes
        hit = (1 - p) * q**k + yes
        fail2 = 1 - 2 * hit + (1 - p) * q**k + yes2
        survive = 1 - (1 - p) * q**k - (0 if constant else yes)
        branches.append((k, pmf[k], yes, yes2, 1 - hit, fail2, survive))
    tails = [fsum(pmf[c + 1 :]) for c in range(b + 1)]
    return pmf[0], branches, tails


def calculate(case, rate, b):
    p, q, r, _ = CASES[case]
    goal = p / (p + (1 - p) * exp(rate * (q - r)))
    d, branches, tails = laws(case, rate, b)

    def state(cap, unused, prior):
        # Only one unused label means no further positive length can start.
        end = 0 if unused == 1 else cap
        over = tails[end]
        terminal = d + over
        s = State(
            terminal * p,
            terminal * p * p,
            d,
            over,
            over / min(2, unused),
            over / unused,
            terminal / unused,
            0,
            d,
            over,
        )
        for k, mass, a, a2, f, f2, alive in branches[:end]:
            z = prior[cap - k]
            s.mean += mass * (a + f * z.mean)
            s.second += mass * (a2 + 2 * (a - a2) * z.mean + f2 * z.second)
            w = mass * f2
            s.zero += w * z.zero
            s.over += w * z.over
            s.two += w * z.two
            s.rest += w * z.rest
            s.both += w * z.both
            s.rows += mass * (k + z.rows)
            s.planned += mass * (1 + z.planned)
            s.fallback += mass * alive * z.fallback
        return s

    free = []
    for c in range(b + 1):
        free.append(state(c, b + 2, free))
    strict = []
    for u in range(1, b + 1):
        strict = [state(c, u, strict) for c in range(u + 1)]
    raw, capped = free[-1], strict[-1]
    a = branches[0][1]
    # Positive excess probabilities can be below binary floating-point range.
    p0 = Decimal(-rate).exp()
    p1 = p0 * rate
    h = p1 * Decimal(branches[0][-1])
    g = p1 * rate / 2 * Decimal(branches[1][-1])
    extra_zero = p1**b * p0
    extra_over = h**b * (1 - p0)
    extra_two = h ** (b - 1) * (1 - p0 - p1) + (b - 1) * h ** (b - 2) * g * (1 - p0)

    def rmse(z, coeff):
        return sqrt(z.second - 2 * goal * z.mean + goal**2 + p * (1 - p) * coeff)

    if not (
        0 <= capped.rows <= raw.rows + 1e-10 <= b + 2e-10
        and abs(raw.rows - capped.rows - a**b) < 1e-10
        and abs(raw.mean - capped.mean) <= a**b + 1e-10
        and abs(
            raw.mean
            - capped.mean
            - (a * branches[0][4]) ** (b - 1) * a * p * (1 - p) * (r - q)
        )
        < 1e-10
        and 0 <= capped.both <= capped.zero + capped.rest + 1e-10
        and capped.rest <= capped.two + 1e-10 <= capped.over + 2e-10
    ):
        raise ArithmeticError((case, rate, b))
    return {
        "raw_mean": raw.mean,
        "raw_rows": raw.rows,
        "raw_one": rmse(raw, raw.zero + raw.over),
        "raw_two": rmse(raw, raw.zero + raw.over / 2),
        "raw_known": rmse(raw, raw.zero),
        "draws_one": raw.planned + raw.fallback,
        "draws_two": raw.planned + 2 * raw.fallback,
        "draws_known": raw.planned,
        "extra_zero": extra_zero,
        "extra_over": extra_over,
        "extra_two": extra_two,
        "above_one": extra_zero + extra_over,
        "above_two": extra_zero + extra_over + extra_two,
        "change_plan": p1**b,
        "cap_mean": capped.mean,
        "cap_return": q + (r - q) * capped.mean,
        "cap_rows": capped.rows,
        "cap_one": rmse(capped, capped.zero + capped.over),
        "cap_two": rmse(capped, capped.zero + capped.two),
        "cap_rest": rmse(capped, capped.zero + capped.rest),
        "cap_both": rmse(capped, capped.both),
        # A suppressed last positive is still one proposal, not an overrun.
        "cap_known": rmse(capped, capped.zero + a * (a * branches[0][5]) ** (b - 1)),
    }


def check_two(case, rate, result):
    """Direct strict B=2 check. At most one positive attempt can fit."""
    p, q, r, constant = CASES[case]
    t = p / (p + (1 - p) * exp(rate * (q - r)))
    d = exp(-rate)
    a, b = d * rate, d * rate**2 / 2
    tail = 1 - d - a - b
    v = p * (1 - p)
    # The last label is Bernoulli(p) after any positive length.
    mse = 0
    known_saving = 0
    for k, prob in [(1, a), (2, b)]:
        for i, prior, mean in [(0, 1 - p, q), (1, p, r)]:
            ws = [(1, mean**k), (0, 1 - mean**k)]
            if i and constant:
                ws = [(mean**k, 1)]
            for w, mass in ws:
                over = 1 - d - (a if k == 1 else 0)
                known_saving += prob * prior * mass * (1 - w) ** 2 * v * over
                for label, chance in [(0, 1 - p), (1, p)]:
                    err = i * w + (1 - w) * label - t
                    mse += prob * prior * mass * chance * err**2
    mse += (d + tail) * (p - t) ** 2
    if abs(result["cap_known"] ** 2 - (mse + v * d - known_saving)) > 1e-12:
        raise ArithmeticError((case, rate, "cap_known"))
    for key, factor in (
        ("cap_one", d + tail),
        ("cap_two", d + tail / 2),
        ("cap_rest", d + tail / 2),
        ("cap_both", (d + tail) / 2),
    ):
        if abs(result[key] ** 2 - mse - v * factor) > 1e-12:
            raise ArithmeticError((case, rate, key))


def records():
    seen = set()
    with Path(__file__).with_name("group.tsv").open() as table:
        for row in csv.DictReader(table, delimiter="\t"):
            name, rate, b = row["case"], int(row["rate"]), int(row["B"])
            if b == 0:
                continue
            key = name, rate, b
            if (
                name not in CASES
                or rate not in (2, 8, 16)
                or b not in (2, 8, 32, 128)
                or key in seen
            ):
                raise ValueError(key)
            seen.add(key)
            results = calculate(name, rate, b)
            if b == 2:
                check_two(name, rate, results)
            for key1, key2 in (
                ("raw_mean", "Batch_second"),
                ("raw_one", "Batch_RMSE"),
                ("raw_known", "Batch_supplied_RMSE"),
            ):
                if abs(results[key1] - float(row[key2])) > 1e-10:
                    raise ArithmeticError((key, key1))
            yield {
                "case": name,
                "rate": rate,
                "B": b,
                "Group": float(row["RMSE"]),
                "Group_return": float(row["value"]),
                **results,
            }
    if len(seen) != 60:
        raise ValueError("missing cases")


def main(args):
    if args not in ([], ["--summary"]):
        raise SystemExit("usage: reserve.py [--summary]")
    rows = list(records())
    if not args:
        print(*rows[0], sep="\t")
        for row in rows:
            print(
                *(
                    f"{x:.12g}" if isinstance(x, (float, Decimal)) else str(x)
                    for x in row.values()
                ),
                sep="\t",
            )
        return
    print("rate\tcontrol\tGroup_wins\tties\tGroup_losses")
    for rate in (2, 8, 16, "all"):
        for label in (
            "raw_one",
            "raw_two",
            "raw_known",
            "cap_one",
            "cap_two",
            "cap_rest",
            "cap_both",
            "cap_known",
        ):
            diff = [r[label] - r["Group"] for r in rows if rate in ("all", r["rate"])]
            wins = sum(x > 1e-10 for x in diff)
            losses = sum(x < -1e-10 for x in diff)
            print(rate, label, wins, len(diff) - wins - losses, losses, sep="\t")


if __name__ == "__main__":
    main(sys.argv[1:])
