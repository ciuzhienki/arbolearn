"""Print reproducible fixed-label controls and comparisons."""

import sys
from itertools import product
from math import exp, expm1, fsum, sqrt

from fixed import CASES, METHODS, RATES, SIZES, continuous, limits, packet


def batch(case, rate, b):
    """Independent centered calculation using explicit product outcomes."""
    tau = case.target(rate)
    lengths = [exp(-rate)]
    for i in range(1, b + 1):
        lengths.append(lengths[-1] * rate / i)
    terms = []
    for k, prob in enumerate(lengths):
        # P(W=1), P(W=0) when returns are binary. Otherwise W is constant.
        branches = [(1 - case.p, case.q0**k, 0)]
        if not case.constant:
            branches.append((case.p, case.q1**k, 1))
        table = []
        for prior, yes, label in branches:
            table.extend(
                [(prob * prior * yes, label, 1), (prob * prior * (1 - yes), label, 0)]
            )
        if case.constant:
            table.append((prob * case.p, 1, case.q1**k))
        terms.append(table)
    means, sampled, supplied = [], [], []
    for capacity in range(b + 1):
        over = max(0.0, 1 - fsum(lengths[: capacity + 1]))
        delta = case.p - tau
        d = [over * delta]
        a = [over * (delta**2 + case.p * (1 - case.p))]
        u = [over * delta**2]
        for k in range(capacity + 1):
            for prob, label, w in terms[k]:
                if w == 1:
                    d.append(prob * (label - tau))
                    a.append(prob * (label - tau) ** 2)
                    u.append(a[-1])
                elif prob:
                    j = capacity - k
                    hit = (label - tau) * w
                    keep = 1 - w
                    d.append(prob * (hit + keep * means[j]))
                    cross = hit * (hit + 2 * keep * means[j])
                    a.append(prob * (cross + keep**2 * sampled[j]))
                    u.append(prob * (cross + keep**2 * supplied[j]))
        means.append(fsum(d))
        sampled.append(fsum(a))
        supplied.append(fsum(u))
    x = tau + means[-1]
    return {
        "second": x,
        "value": case.value(x),
        "TV": abs(means[-1]),
        "RMSE": sqrt(sampled[-1]),
        "supplied": sqrt(supplied[-1]),
    }


def matrix(methods=METHODS):
    for case, rate, b in product(CASES, RATES, SIZES):
        policies = {m: packet(case, rate, b, m) for m in methods}
        yield (case.name, rate, b), case.target(rate), policies, batch(case, rate, b)


def emit(*row):
    print(*(f"{v:.12g}" if isinstance(v, float) else str(v) for v in row), sep="\t")


def summary(data):
    emit("rate", "alternative", "metric", "cells", "wins", "ties", "losses")
    for rate, method, metric in product(
        (*RATES, "all"),
        ("Batch", "Supplied", "Split", "Rows", "Pair", "Twins"),
        ("TV", "RMSE", "value"),
    ):
        diffs = []
        for (case, r, b), _, policies, ref in data:
            if (
                not b
                or rate not in (r, "all")
                or (case == "Tied" and metric == "value")
            ):
                continue
            x = policies["Group"][metric]
            if method in ("Batch", "Supplied"):
                y = ref[
                    "supplied" if metric == "RMSE" and method == "Supplied" else metric
                ]
            else:
                y = policies[method][metric]
            diffs.append((x - y) if metric == "value" else (y - x))
        emit(
            rate,
            method,
            metric,
            len(diffs),
            sum(x > 1e-10 for x in diffs),
            sum(abs(x) <= 1e-10 for x in diffs),
            sum(x < -1e-10 for x in diffs),
        )


def group_table():
    first = True
    for key, tau, policies, ref in matrix(("Group", "Split")):
        group = policies["Group"]
        split = policies["Split"]
        if first:
            emit(
                "case",
                "rate",
                "B",
                "target",
                *group,
                "Batch_second",
                "Batch_TV",
                "Batch_RMSE",
                "Batch_supplied_RMSE",
                "Split_second",
                "Split_TV",
                "Split_RMSE",
            )
            first = False
        emit(
            *key,
            tau,
            *group.values(),
            ref["second"],
            ref["TV"],
            ref["RMSE"],
            ref["supplied"],
            split["second"],
            split["TV"],
            split["RMSE"],
        )


def main(args):
    if args == ["--continuous"]:
        emit("rate", "B", "target", "Group", "Rows", "Pair", "Twins")
        for rate, b in product(RATES, SIZES):
            emit(rate, b, 1 / (-expm1(-rate)) - 1 / rate, *continuous(rate, b).values())
    elif args == ["--limits"]:
        emit("rate", *limits(RATES[0]))
        for rate in RATES:
            emit(rate, *limits(rate).values())
    elif args == ["--summary"]:
        summary(list(matrix()))
    elif args == ["--group"]:
        group_table()
    elif args == ["--batch"]:
        emit("case", "rate", "B", "second", "value", "TV", "RMSE", "supplied")
        for case, rate, b in product(CASES, RATES, SIZES):
            emit(case.name, rate, b, *batch(case, rate, b).values())
    elif not args:
        first = True
        for key, tau, policies, _ in matrix():
            for rule, vals in policies.items():
                if first:
                    emit(
                        "case", "rate", "B", "method", "target", *vals, "supplied_RMSE"
                    )
                    first = False
                emit(
                    *key,
                    rule,
                    tau,
                    *vals.values(),
                    vals["RMSE"] if key[-1] else vals["TV"],
                )
    else:
        raise SystemExit(
            "usage: compare.py [--group | --summary | --continuous | --limits | --batch]"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
