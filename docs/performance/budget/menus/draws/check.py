"""Integrate the 16-draw comparison over the conditional simulator law."""

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache, lru_cache
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from confirm import PRIZE
from depth import EPS, TASKS, mean_se
from tail import TEST

ROOT = (
    "draw_root,block,task,stream,offset,fit_seed,eval_seed,draw_seed,width,"
    "prefix_visits,prefix_rows,visits,rows,prefix,full,winner,prefix_regret,full_regret"
)
LAW = "draw_law,block,task,stream,offset,action,n,mean,payoff,probability,fitted,..."
INDEX = (
    "block,task,stream,offset,prefix,full,draw16,model,critic,best,"
    "prefix_regret,full_regret,switch_probability,tie_probability"
)
COSTS = (
    "initial,prefix_visits,prefix_rows,visits,rows,disagree,draws,steps,bernoulli,"
    "sample_switch,sample_tie,expected_switches,expected_ties"
)


def records(path, first=ROOT, second=LAW):
    prefix = first.partition("_")[0] + "_"
    header = finished = False
    with path.open(encoding="utf-8") as log:
        for line in log:
            if line.rstrip().endswith(first):
                assert not header
                if second is not None:
                    assert next(log).rstrip() == second
                header = True
            elif line.startswith(prefix):
                assert header and not finished
                yield line.rstrip().split(",")
            elif line.startswith("test result:"):
                assert line.startswith("test result: ok.") and header and not finished
                finished = True
    assert finished


def scale(values):
    """Common denominator for the binary inputs, before normalization."""
    terms = [x.as_integer_ratio() for x in values]
    unit = math.lcm(*(b for _, b in terms))
    return [a * (unit // b) for a, b in terms], unit


@cache
def patterns(k, n):
    if k == 1:
        return (((n,), 1),)
    return tuple(
        ((i, *tail), math.comb(n, i) * mult)
        for i in range(n + 1)
        for tail, mult in patterns(k - 1, n - i)
    )


@lru_cache(maxsize=8)
def weighted_patterns(weights, n):
    # Reuse probabilities across states. Bound the cache because distinct
    # Bernoulli rates can produce a new law on every draw.
    powers = [[w**i for i in range(n + 1)] for w in weights]
    return tuple(
        (counts, mult * math.prod(p[i] for p, i in zip(powers, counts, strict=True)))
        for counts, mult in patterns(len(weights), n)
    )


def distribution(payoffs, probabilities, n=16):
    """Integer multinomial weights keyed by the once-rounded exact mean."""
    assert 1 <= len(payoffs) == len(probabilities) <= 3 and 1 <= n <= 16
    x, unit = scale(payoffs)
    weights, _ = scale(probabilities)
    assert min(weights) >= 0 and sum(weights) > 0
    result = Counter()
    for counts, weight in weighted_patterns(tuple(weights), n):
        if weight:
            total = sum(y * i for y, i in zip(x, counts, strict=True))
            result[total / (n * unit)] += weight
    assert sum(result.values()) == sum(weights) ** n
    return result


def events(left, right):
    """Count strict switches and ties in a single pass over sorted means."""
    below = switch = tie = 0
    points = iter(sorted(left.items()))
    head = next(points, None)
    for value, weight in sorted(right.items()):
        while head is not None and head[0] < value:
            below += head[1]
            head = next(points, None)
        switch += below * weight
        tie += left.get(value, 0) * weight
    total = sum(left.values()) * sum(right.values())
    assert 0 <= switch <= switch + tie <= total
    return Fraction(switch, total), Fraction(tie, total)


class Law(NamedTuple):
    sample: float
    means: Counter
    critic: Fraction
    model: Fraction


def simulator(task, values, probabilities):
    assert all(map(math.isfinite, values))
    assert all(0 <= p <= 1 for p in probabilities)
    if task == "Contracts":
        assert values == [0, PRIZE] and probabilities[0] == 1 - probabilities[1]
        probabilities = [1 - Fraction(probabilities[1]), probabilities[1]]
    else:
        assert len(values) == 3
        assert all(abs(p - 1 / 3) <= math.ulp(1 / 3) for p in probabilities)
    return probabilities, distribution(values, probabilities)


def law(row, key, action):
    assert row[:7] == list(map(str, ("draw_law", *key, action, 16)))
    contracts = key[1] == "Contracts"
    assert len(row) == 8 + 3 * (2 if contracts else 3)
    mean, *atoms = map(float, row[7:])
    assert math.isfinite(mean) and all(map(math.isfinite, atoms))
    values = atoms[::3]
    true, fitted = atoms[1::3], atoms[2::3]
    assert all(0 <= p <= 1 for p in fitted)
    assert sum(fitted) == 1 and all((16 * p).is_integer() for p in fitted)
    true, means = simulator(key[1], values, true)
    assert mean in means, (key, action, mean)

    def expected(masses):
        probs = list(map(Fraction, masses))
        return sum(Fraction(x) * p for x, p in zip(values, probs, strict=True)) / sum(
            probs
        )

    return Law(mean, means, expected(true), expected(fitted))


def effects(x, y, observed, model, critic, switch, tie):
    """Keep probabilities exact even when the full action almost always wins."""
    x, y = Fraction(x), Fraction(y)
    best = min(x, y)
    expected = x + switch * (y - x)
    c = y if critic else x
    sampling = expected - c
    continuation = c - best
    assert best + continuation + sampling == expected
    return {
        "primary": sampling - continuation,
        "sampling": sampling,
        "continuation": continuation,
        "model": (y if model else x) - c,
        "pair": best,
        "expected": expected,
        "vs_prefix": expected - x,
        "vs_full": expected - y,
        "tie_to_full": tie * (y - x),
        "seeded_minus_expected": (y if observed else x) - expected,
    }


def root(rows, key, cases, cost):
    block, task, stream, offset = key
    fit = (
        0x6472_6177_0000_0000
        + block * 10_000_000
        + TASKS.index(task) * 1_000_000
        + stream * 4096
    )
    seed = fit + 1024 + offset
    row = next(rows)
    assert row[:8] == list(map(str, ("draw_root", *key, fit, seed, seed | (1 << 63))))
    width, pv, pr, fv, fr, p, f, winner = map(int, row[8:16])
    x, y = map(float, row[16:])
    assert 0 <= min(x, y) and math.isfinite(x) and math.isfinite(y)
    slots = 8 if task == "Contracts" else 4
    assert 0 <= p < slots and 0 <= f < slots and len({p, f}) <= width <= slots
    live = int(width > 1)
    assert (pv, fv) == (8 * live, 128 * live)
    assert live <= pr <= pv and pr <= fr <= pr + fv - pv
    cost.update(initial=live, prefix_visits=pv, prefix_rows=pr, visits=fv, rows=fr)
    # Exploratory split of the same lower bound. Keep every root, including
    # those on which both recommendations are forced by a singleton menu.
    group = "singleton" if not live else "agreement" if p == f else "changed"
    cost[group, "roots"] += 1
    cost[group, "losses"] += min(x, y) > EPS
    cost[group, "floor"] += Fraction(min(x, y))
    if p == f:
        assert x == y and winner == p
        return effects(x, y, False, False, False, 0, 0)
    a, b = (law(next(rows), key, action) for action in (p, f))
    observed, model, critic = (
        b.sample > a.sample,
        b.model > a.model,
        b.critic > a.critic,
    )
    assert winner == (f if observed else p)
    switch, tie = events(a.means, b.means)
    extra = 32 if task == "Contracts" else 0
    cost.update(
        disagree=1,
        draws=32,
        steps=32 + extra,
        bernoulli=extra,
        sample_switch=observed,
        sample_tie=a.sample == b.sample,
        expected_switches=switch,
        expected_ties=tie,
    )
    cases.append(
        [
            *key,
            p,
            f,
            winner,
            f if model else p,
            f if critic else p,
            f if y < x else p,
            x,
            y,
            float(switch),
            float(tie),
        ]
    )
    metrics = effects(x, y, observed, model, critic, switch, tie)
    if task == "Contracts":
        assert metrics["continuation"] < EPS
        assert abs((a.critic - b.critic) - (y - x)) < EPS
    return metrics


def panel(rows, block, task, cases, summary, costs, restriction):
    work = Counter()
    values = defaultdict(list)
    for stream in range(32):
        for offset in range(TEST):
            key = block, task, stream, offset
            for name, value in root(rows, key, cases, work).items():
                values[name].append(float(value))
    costs.append([block, task, *(work[k] for k in COSTS.split(","))])
    groups = ("singleton", "agreement", "changed")
    assert sum(work[g, "roots"] for g in groups) == 32 * TEST
    assert work["changed", "roots"] == work["disagree"]
    assert math.isclose(
        sum(work[g, "floor"] for g in groups), math.fsum(values["pair"]), rel_tol=1e-14
    )
    for g in groups:
        restriction.append(
            [
                block,
                task,
                g,
                work[g, "roots"],
                work[g, "losses"],
                work[g, "floor"] / (32 * TEST),
            ]
        )
    for name, data in values.items():
        fits = [math.fsum(data[i : i + TEST]) / TEST for i in range(0, len(data), TEST)]
        omitted = [math.fsum(fits[:i] + fits[i + 1 :]) / 31 for i in range(32)]
        worst = max(data)
        stream, offset = divmod(data.index(worst), TEST)
        case = f"{stream}/{offset}" if worst > 0 else ""
        summary.append(
            [
                block,
                task,
                name,
                *mean_se(fits),
                min(omitted),
                max(omitted),
                math.fsum(x for x in data if x > 0),
                math.fsum(x for x in data if x < 0),
                max(0, worst),
                case,
            ]
        )


def check_csv(name, rows, write):
    path = HERE / f"{name}.csv"
    table = [
        [
            f"{float(v):.12g}" if isinstance(v, (float, Fraction)) else str(v)
            for v in row
        ]
        for row in rows
    ]
    if write:
        with path.open("w", encoding="utf-8", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows(table)
    with path.open(encoding="utf-8") as data:
        for expected, stored in zip(table, csv.reader(data), strict=True):
            assert expected == stored, (expected, stored)
    print(name, len(table) - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--write-index", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python without -O")
    rows = records(args.log)
    cases = [INDEX.split(",")]
    costs = [["block", "task", *COSTS.split(",")]]
    restriction = [["block", "task", "group", "roots", "losses", "contribution"]]
    summary = [
        [
            "block",
            "task",
            "metric",
            "mean",
            "se",
            "loo_min",
            "loo_max",
            "positive",
            "negative",
            "worst",
            "case",
        ]
    ]
    for block in range(2):
        for task in TASKS:
            panel(rows, block, task, cases, summary, costs, restriction)
    assert next(rows, None) is None
    check_csv("cases", cases, args.write_index)
    check_csv("costs", costs, args.write_index)
    check_csv("summary", summary, args.write_index)
    check_csv("restriction", restriction, args.write_index)


if __name__ == "__main__":
    main()
