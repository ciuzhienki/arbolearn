# usage: python3 -BS review.py --records DIRECTORY
"""Screen two replacements on development fits without fitting another network."""

import argparse
import math
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import fmean

import split
from audit import returns
from cohort import COUNTS, FIXED, TOL, require
from split import HERE
from tables import LIMIT, table


def winner(values):
    peak = max(values.values())
    return next(k for k, score in values.items() if peak - score <= TOL)


def choose(task, training, options):
    return winner(
        {
            k: fmean(returns(task, row.policies[k])[0] for row in training)
            for k in options
        }
    )


def difference(task, left, right):
    mean, reset = left[0] - right[0], left[1] - right[1]
    return mean, reset, int(min(mean, reset) < -LIMIT[task])


def exchange(changes, count, evaluate):
    results = [evaluate(key) for key in combinations(changes, count)]
    require(len(results) == math.comb(len(changes), count), "missing exchange")
    return fmean(v[0] for v in results), fmean(v[2] for v in results), len(results)


def proposals(sample, fixed):
    proposal = sample.policies[1]
    for s, (a, b) in enumerate(zip(fixed, proposal, strict=True)):
        if a == b:
            continue
        counts = sample.counts[s]
        require(min(counts[a], counts[b]) > 0, "unsupported switch")
        noise = Fraction(1, counts[a]) + Fraction(1, counts[b])
        pair = [branch[s] for branch in sample.halves]
        agree = all(winner(row) == b for row in pair)
        gaps = [row[b] - row[a] for row in pair if a in row and b in row]
        yield s, agree, min(gaps) if len(gaps) == 2 else None, noise


def compare(task, sample, model, floor):
    base = sample.policies[model]
    full = sample.policies[1]
    anchor = returns(task, base)
    planned = returns(task, full)
    tuned = returns(task, sample.policies[floor])

    def replace(indices):
        actions = bytearray(base)
        for i in indices:
            actions[i] = full[i]
        return returns(task, bytes(actions))

    def evaluate(indices):
        return difference(task, replace(indices), anchor)

    offers = list(proposals(sample, base))
    all_changes = [s for s, *_ in offers]
    agreement = [s for s, ok, *_ in offers if ok]
    positive = [s for s, _, g, _ in offers if g is not None and g > TOL]
    records = {}
    for method, indices in (("agreement", agreement), ("gap", positive)):
        score = replace(indices)
        mean, reset, severe = difference(task, score, anchor)
        matched, risk, count = exchange(all_changes, len(indices), evaluate)
        records[method] = (
            anchor[0],
            planned[0],
            tuned[0],
            score[0],
            mean,
            reset,
            mean - matched,
            score[0] - planned[0],
            score[0] - tuned[0],
            len(all_changes),
            len(indices),
            int(bool(indices)),
            count,
            severe,
            risk,
            difference(task, planned, anchor)[2],
            difference(task, tuned, anchor)[2],
            difference(task, score, planned)[2],
            difference(task, score, tuned)[2],
        )
    return records, [(weight, gap, *evaluate([s])) for s, _, gap, weight in offers]


def report(folder):
    import risks

    rows = defaultdict(list)
    changes = defaultdict(list)
    choices = []
    for logger, (task, end), samples in split.read(folder):
        for held in (0, 1):
            training = samples[1 - held :: 2]
            fixed = choose(task, training, FIXED)
            floor = choose(task, training, COUNTS)
            choices.append(
                (logger, task, end, "odd" if not held else "even", fixed, floor)
            )
            for sample in samples[held::2]:
                for label, anchor in (("selected", fixed), ("preset", "ema4")):
                    outcomes, single = compare(task, sample, anchor, floor)
                    for population in (logger, "both"):
                        key = task, end, population
                        if label == "selected":
                            changes[key].append(single)
                        for rule, values in outcomes.items():
                            rows[*key, label, rule].append(values)
    summary = []
    for key, values in rows.items():
        require(len(values) == split.N * (1 + (key[2] == "both")), "wrong fit count")
        terms = [
            fmean(column) if i < 9 else math.fsum(column)
            for i, column in enumerate(zip(*values, strict=True))
        ]
        summary.append((*key, len(values), *terms))
    return {
        "summary.tsv": table(
            "task updates logger anchor rule fits fixed full tuned policy "
            "delta reset_delta vs_exchange vs_full vs_tuned "
            "offered accepted changed subsets severe exchange_severe full_severe "
            "tuned_severe severe_vs_full severe_vs_tuned",
            summary,
        ),
        "folds.tsv": table("logger task updates held average floor", choices),
        "coverage.tsv": risks.table_for(changes),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    args = parser.parse_args()
    results = report(args.records)
    for name, text in results.items():
        require(text == (HERE / name).read_text(), f"different table {name}")
    print(results["summary.tsv"], end="")
