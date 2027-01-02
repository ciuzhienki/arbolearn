"""Check the published paired contrasts and every failure mask from per-fit returns."""

from csv import DictReader
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev
from sys import argv

from report import PAIRS, RULES

TOL = 1e-9


def read(folder, name):
    with (folder / f"{name}.csv").open() as rows:
        return list(DictReader(rows))


def index(folder, name, *fields):
    rows = read(folder, name)
    table = {(r["task"], int(r["first"]), *(r[k] for k in fields)): r for r in rows}
    assert len(table) == len(rows)
    return table


def check(row, field, expected):
    actual = float(row[field])
    assert isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-14), (
        row["task"],
        row["first"],
        field,
        expected,
        actual,
    )


def effect(row, field, values):
    check(row, field, mean(values))
    check(row, field + "_se", stdev(values) / 16)
    check(row, field + "_negative", sum(x < -TOL for x in values))
    check(row, field + "_positive", sum(x > TOL for x in values))
    check(row, field + "_min", min(values))
    check(row, field + "_seed", int(row["first"]) + values.index(min(values)))


def verify(folder):
    keys = list(product(("Lake", "Cliff", "Contracts"), (31834000, 31835000)))
    pairs = [(a, "A") for a in RULES[1:]] + list(PAIRS)
    fits = index(folder, "fits")
    losses = index(folder, "cases")
    arms = index(folder, "arms", "arm")
    paired = index(folder, "paired", "arm", "reference")
    assert len(fits) == len(losses) == len(keys)
    assert len(arms) == len(keys) * len(RULES)
    assert len(paired) == len(keys) * len(pairs)
    for task, first in keys:
        rows = read(folder, f"scores-{task.lower()}-{first}")
        assert [int(row["seed"]) for row in rows] == list(range(first, first + 256))

        cols = {name: [float(r[name]) for r in rows] for name in rows[0]}
        assert all(isfinite(x) for xs in cols.values() for x in xs)
        fit, cases = fits[task, first], losses[task, first]
        for policy in ("u", "s"):
            effect(fit, f"gap_{policy}", cols[f"gap_{policy}"])
            check(fit, f"tv_{policy}", mean(cols[f"tv_{policy}"]))
        scores = {}
        for arm in RULES:
            short, long = cols[f"{arm}_8"], cols[f"{arm}_128"]
            change = [y - x for x, y in zip(short, long)]
            loss = [max(-x, 0) for x in change]
            upside = [max(x, 0) for x in change]
            scores[arm] = {"j8": short, "j128": long, "loss": loss, "upside": upside}
            summary = arms[task, first, arm]
            check(summary, "losing", sum(x > TOL for x in loss))
            for field, values in scores[arm].items():
                check(summary, field, mean(values))
                if field != "upside":
                    bad = [
                        x > TOL if field == "loss" else x + TOL < y
                        for x, y in zip(values, scores["A"][field])
                    ]
                    assert int(cases[f"{arm}_{field}"], 16) == sum(
                        1 << i for i, x in enumerate(bad) if x
                    )
        for a, b in pairs:
            row = paired[task, first, a, b]
            for field, xs in scores[a].items():
                ys = scores[b][field]
                if field == "loss":
                    effect(row, "saved", [y - x for x, y in zip(xs, ys)])
                else:
                    effect(row, field, [x - y for x, y in zip(xs, ys)])
            check(
                row,
                "no_long_gain",
                sum(
                    x + TOL < y and u <= v + TOL
                    for x, y, u, v in zip(
                        scores[a]["loss"],
                        scores[b]["loss"],
                        scores[a]["j128"],
                        scores[b]["j128"],
                    )
                ),
            )
    print(
        f"Verified {len(keys) * 256} paired fits, {len(keys) * len(pairs)} contrasts, and all loss masks."
    )


if __name__ == "__main__":
    verify(Path(argv[1]))
