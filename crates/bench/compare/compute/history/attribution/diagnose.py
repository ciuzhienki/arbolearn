# usage: python3 -BS diagnose.py --records DIR
"""Use the existing first-policy logs to separate five signed contributions."""

import argparse
import csv
import gzip
import itertools
import json
import statistics as st
import sys
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "first"
sys.path.insert(1, str(FIRST))
from tables_first import bottom, table
from world import (
    COUNT,
    EPS,
    METHODS,
    POSITIONS,
    REGIMES,
    TASKS,
    N,
    law,
    process,
    require,
)

# isort: split
from review import (
    DISCOUNT,
    decision,
    exact_rank,
    feature,
    inverse,
    multiply,
    verify_manifest,
)

MODEL = METHODS.index("LinearModel")
PATH = ("Observed", "Expected", "Balanced", "LeastSquares", "Source", "Informed")
STEPS = ("noise", "coverage", "penalty", "approximation", "transfer")


def as_decimal(x):
    return D(x.numerator) / x.denominator


@cache
def anchors_at(task, anchors):
    cells = []
    for i in range(30):
        t, s = divmod(i % 6, 2)
        x = F(anchors[i // 6], 8)
        row = []
        for a in range(3):
            p, (r0, r1) = law(task, x, t, s, a)
            row.append((as_decimal((r0 + (r1 - r0) * p) / 100), as_decimal(p)))
        cells.append((feature(anchors[i // 6], i), row))
    return cells


@cache
def expected(task, anchors, counts=None, penalty=1):
    """Keep each empirical row weight and substitute its population moments."""
    cells = anchors_at(task, anchors)
    coefficients = []
    deficient = False
    for live, a in itertools.product(range(2), range(3)):
        gram = [[D(penalty * (i == k)) for k in range(6)] for i in range(6)]
        rhs = [D(0)] * 6
        rows = []
        for j, (z, targets) in enumerate(cells):
            if live and j % 6 >= 4:
                continue
            n = D(256) / 3 if counts is None else D(counts[j][a])
            if not n:
                continue
            rows.append(z)
            for i, v in enumerate(z):
                rhs[i] += n * v * targets[a][live]
                for k, u in enumerate(z):
                    gram[i][k] += n * v * u
        deficient = deficient or exact_rank(rows) < 6
        inv, _ = inverse(gram)
        require(inv is not None, "unusable design")
        w = multiply(inv, rhs)
        require(
            max(abs(x - y) for x, y in zip(multiply(gram, w), rhs, strict=True))
            < D("1e-30"),
            "moment equation",
        )
        coefficients.append(w)
    require(counts is not None or not deficient, "balanced design rank")
    return policy(coefficients), deficient


@cache
def queries():
    return [feature(as_decimal(x) * 8, i) for x in POSITIONS for i in range(6)]


def policy(coefficients):
    columns = [multiply(queries(), w) for w in coefficients]
    values = [[D(0)] * 3 for _ in range(48)]
    for i in reversed(range(48)):
        for a in range(3):
            q = columns[a][i]
            if i % 6 < 4:
                p = max(0, min(1, columns[a + 3][i]))
                k = (i // 2 + 1) * 2
                q += DISCOUNT * ((1 - p) * max(values[k]) + p * max(values[k + 1]))
            values[i][a] = q
    return tuple(decision(values))


def observed(fit):
    rows = [row for group in fit["values"] for row in group[MODEL]]
    actions = tuple(
        next(a for a, v in enumerate(row) if max(row) - v <= EPS) for row in rows
    )
    # Use the archived coefficients. No realized regression is repeated.
    w = [[D(v) for v in row] for block in fit["linear"] for row in block]
    require(actions == policy(w), "published action mismatch")
    return actions


@cache
def optimum(task, regime):
    env = process(task, regime)
    actions = tuple(row.index(max(row)) for row in env.actions)
    require(abs(env.evaluate(actions)[0] - env.top) < EPS, "informative optimum")
    return actions


@cache
def score(task, regime, actions):
    return process(task, regime).evaluate(actions)[0]


def menus(task, x, changed):
    """Exact return for all 3^6 policies at one x in lexicographic order."""
    states = [(0, 0)]
    for t in reversed(range(3)):
        choices = [[], []]
        for s, a in itertools.product(range(2), range(3)):
            p, (lo, hi) = law(task, x, t, s, a)
            if changed:
                p = F(1, 10) + F(4, 5) * p
            choices[s].append(((lo + (hi - lo) * p) / 100, F(19, 20) * p))
        following = states
        states = []
        for left, right in itertools.product(*choices):
            for bad, good in following:
                states.append(
                    tuple(
                        r + F(19, 20) * bad + beta * (good - bad)
                        for r, beta in (left, right)
                    )
                )
    return [(a + b) / 2 for a, b in states]


def bound(task):
    costs = []
    for x in POSITIONS:
        source = menus(task, x, False)
        shift = menus(task, x, True)
        pairs = list(zip(source, shift, strict=True))
        best = max(pairs, key=sum)
        costs.append((max(source), max(shift), shift[source.index(max(source))], *best))
    top, new, unchanged, left, right = [
        float(sum(v) / len(v)) for v in zip(*costs, strict=True)
    ]
    require(
        max(
            abs(top - process(task, "source").top),
            abs(new - process(task, "shift").top),
            abs(unchanged - score(task, "shift", optimum(task, "source"))),
        )
        < EPS,
        "menu reference",
    )
    floor = (top + new - left - right) / 2
    require(-EPS <= floor <= (new - unchanged) / 2 + EPS, "common policy bound")
    return (
        task,
        top,
        new,
        unchanged,
        new - unchanged,
        left,
        right,
        floor,
        process(task, "shift").gap / 2,
    )


def outcomes(folder, task):
    result = {(k, g): [] for k in (1, 2) for g in REGIMES}
    for block in "AB":
        with gzip.open(folder / f"{block}-{task}.gz", "rb") as src:
            for i, k in itertools.product(range(COUNT), (1, 2)):
                entry, fit = map(json.loads, next(src).split(b"\t"))
                j, width, layout, cells = entry
                require((i, k) == (j, width), "history order")
                anchors = tuple(layout)
                counts = tuple(tuple(v[0] for v in row) for row in cells)
                require(
                    all(sum(row) == 256 and row.count(256 // k) == k for row in counts),
                    "budget",
                )
                same, deficient = expected(task, anchors, counts)
                plans = (
                    observed(fit),
                    same,
                    expected(task, anchors)[0],
                    expected(task, anchors, None, 0)[0],
                    optimum(task, "source"),
                )
                for regime in REGIMES:
                    values = tuple(
                        score(task, regime, p) for p in (*plans, optimum(task, regime))
                    )
                    result[k, regime].append((values, deficient))
            require(not src.read(1), "extra logs")
    return result


def summarize(task, k, g, rows, ref):
    m = process(task, g)
    values = list(zip(*(r for r, _ in rows), strict=True))
    require(len(rows) == N and len(values) == len(PATH), "counts")
    high = [[m.top - r >= m.gap / 2 for r in v] for v in values]
    ranks = [d for _, d in rows]
    for field, x in (
        ("mean", st.fmean(values[0])),
        ("low10", bottom(values[0])),
        ("worst", min(values[0])),
        ("high", sum(high[0])),
    ):
        require(abs(float(ref[field]) - x) < EPS, "published " + field)
    gains = [0.0] * N
    for j, name in enumerate(STEPS):
        x, y = values[j : j + 2]
        u, v = high[j : j + 2]
        change = [b - a for a, b in zip(x, y, strict=True)]
        for i, delta in enumerate(change):
            gains[i] += delta
        exits = sum(a and not b for a, b in zip(u, v, strict=True))
        entries = sum(b and not a for a, b in zip(u, v, strict=True))
        require(sum(u) - exits + entries == sum(v), "events")
        yield (
            task,
            k,
            g,
            name,
            PATH[j],
            PATH[j + 1],
            st.fmean(x),
            st.fmean(y),
            st.fmean(change),
            bottom(x),
            bottom(y),
            bottom(y) - bottom(x),
            sum(u),
            sum(v),
            exits,
            entries,
            sum(a > EPS for a in change),
            sum(a < -EPS for a in change),
            min(change),
            max(change),
            sum(ranks),
            sum(a and b for a, b in zip(ranks, u, strict=True)),
        )
    require(
        all(
            abs(m.top - r - gain) < EPS
            for r, gain in zip(values[0], gains, strict=True)
        ),
        "regret sum",
    )


def tables(records):
    verify_manifest(HERE / "source.sha256", HERE)
    verify_manifest(FIRST / "records.sha256", records)
    with (FIRST / "policies.tsv").open() as f:
        ref = {
            (r["task"], int(r["visible"]), r["dynamics"]): r
            for r in csv.DictReader(f, delimiter="\t")
            if r["method"] == "LinearModel"
        }
    rows = []
    with localcontext() as ctx:
        ctx.prec = 44
        for task in TASKS:
            for (k, g), data in outcomes(records, task).items():
                rows.extend(summarize(task, k, g, data, ref[task, k, g]))
    return {
        "steps.tsv": table(
            "task visible dynamics term before after mean_before mean_after gain low10_before low10_after low10_gain high_before high_after exits entries helped hurt worst best original_rank_deficit high_before_in_deficit",
            rows,
        ),
        "bounds.tsv": table(
            "task source_opt shift_opt source_on_shift transfer_loss common_source common_shift mean_floor high_threshold_shift",
            map(bound, TASKS),
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    output = tables(args.records)
    if args.write:
        args.write.mkdir(exist_ok=False)
    for filename, body in output.items():
        if args.write:
            (args.write / filename).write_text(body)
        else:
            require((HERE / filename).read_text() == body, filename)
    print(output["bounds.tsv"], end="")
