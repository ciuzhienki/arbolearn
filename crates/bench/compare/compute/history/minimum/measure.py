# usage: python3 -BS measure.py --records DIRECTORY [--build DIRECTORY] [--workers N] [--retrained]
"""Train or independently check the paired CPU panels and frozen summaries."""

import argparse
import hashlib
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from check_minimum import (
    BUDGETS,
    HERE,
    candidates,
    e,
    lag,
    opening,
    panel,
    require,
    run,
    source,
    tune,
    verify_manifest,
)

CELLS = ("seen", "gap", "shift", "both")
T95 = 2.79665471835626
LABELS = ("Q*", "D*", "M*", "P")
PAIRS = (
    ("M*", "Q*"),
    ("M*", "D*"),
    ("M*", "P"),
    *((f"M14{r}", f"{control}14{r}") for r in "LU" for control in "QD"),
)


def law(task, xs, shift):
    table = []
    for k, (p, r, b) in enumerate(e.laws(task, xs)):
        if shift:
            p = 0.15 + 0.70 * p
        table.append((r + b * p, p if k % 18 < 12 else 0.0))
    return table


def evaluate(row, anchors, chosen, results):
    task = row["args"][4]
    for cell in CELLS:
        gap = cell in ("gap", "both")
        table = law(task, e.MIDPOINTS if gap else anchors, cell in ("shift", "both"))
        best, q = lag.backward(table)
        optimum = st.fmean(best)
        region = slice(30, None) if gap else slice(0, 30)
        scores = slice(90, None) if gap else slice(0, 90)
        visible = None if gap else row["data"]["visible"]
        for j, n in enumerate(BUDGETS):
            for key, (policy, pred) in candidates(row, j):
                measurements = lag.metrics(
                    table, q, policy[region], pred[scores] if pred else None, visible
                )
                shortfall = optimum - measurements[0]
                require(shortfall >= -1e-10, "optimal value")
                values = (*measurements, shortfall, int(shortfall >= 0.025))
                for name in (
                    key,
                    *(k for k, v in zip(LABELS, chosen[task], strict=True) if v == key),
                ):
                    results[task, n, cell, name].append(values)


def contrast(left, right, primary):
    diff = [x[0] - y[0] for x, y in zip(left, right, strict=True)]
    require(len(diff) == 96, "sample size")
    first, second = st.fmean(diff[:48]), st.fmean(diff[48:])
    delta = st.fmean(diff)
    half = T95 * st.stdev(diff) / math.sqrt(96)
    severe = sum(x <= -0.025 for x in diff)
    passed = delta >= 0.0005 and delta > half and min(first, second) > 0 and not severe
    interval = (delta - half, delta + half, int(passed)) if primary else ("", "", "")
    return (
        first,
        second,
        delta,
        sum(x < -1e-10 for x in diff),
        min(diff),
        st.fmean(sorted(diff)[:5]),
        severe,
        *interval,
    )


def mean(col):
    return "" if col[0] is None else st.fmean(col)


def reports(results, clocks):
    policies = [
        (
            "task",
            "updates",
            "domain",
            "key",
            "return",
            "first",
            "regret",
            "hits",
            "agreement",
            "gap_error",
            "outside",
            "shortfall",
            "severe",
        )
    ]
    pairs = [
        (
            "task",
            "updates",
            "domain",
            "left",
            "right",
            "a",
            "b",
            "delta",
            "losses",
            "min",
            "tail",
            "severe",
            "low",
            "high",
            "pass",
        )
    ]
    for key, rows in sorted(results.items()):
        require(len(rows) == 96, "policy sample")
        cols = list(zip(*rows, strict=True))
        policies.append((*key, *map(mean, cols[:-1]), sum(cols[-1])))
    for task, n, cell in sorted({k[:3] for k in results}):
        for left, right in PAIRS:
            primary = cell == "gap" and right in ("Q*", "D*")
            pairs.append(
                (
                    task,
                    n,
                    cell,
                    left,
                    right,
                    *contrast(
                        results[task, n, cell, left],
                        results[task, n, cell, right],
                        primary,
                    ),
                )
            )
    require(sum(r[-1] != "" for r in pairs[1:]) == 8, "primary family")
    arms = [
        (
            "panel",
            "task",
            "key",
            "updates",
            "fits",
            "initialize",
            "train",
            "average",
            "last",
            "uniform",
            "current_rows",
            "frozen_rows",
            "online_rows",
            "copies",
        )
    ]
    shared = [
        (
            "panel",
            "task",
            "key",
            "updates",
            "fits",
            "sample",
            "count",
            "complete",
            "pool",
            "solve",
            "regress",
            "pooled",
            "local_queries",
            "quadratic_queries",
            "pooled_queries",
        )
    ]
    for group, times in sorted(clocks.items()):
        _, _, key, n = group
        means = [st.fmean(v) for v in zip(*times, strict=True)]
        if key == "shared":
            shared.append((*group, len(times), *means))
        else:
            arms.append(
                (
                    *group,
                    len(times),
                    *means,
                    n * 30,
                    n * 20,
                    n * 20 if key[0] in "DM" else 0,
                    n // int(key[1:]),
                )
            )
    return {
        "policies.tsv": policies,
        "pairs.tsv": pairs,
        "training.tsv": arms,
        "shared.tsv": shared,
    }


def process(opt):
    source()
    directory = opt.records
    if opt.build:
        directory.mkdir(parents=True, exist_ok=True)
        require(
            (opt.build / "rust.sha256").read_bytes()
            == (HERE / "rust.sha256").read_bytes(),
            "build",
        )
    elif not opt.emit:
        names = verify_manifest(directory, "records.sha256")
        require(
            sorted(p.name for p in directory.iterdir() if p.name != "records.sha256")
            == names,
            "archive membership",
        )

    def compare(name, text, emit=False):
        path = HERE / name
        if emit:
            with path.open("x") as f:
                f.write(text)
        require(path.read_text() == text, name)

    clocks = defaultdict(list)
    results = defaultdict(list)
    hashes = []
    stats = [["panel", "max_error"]]
    chosen = {}
    seen = set()
    for name in run.SIZES:
        bases = opening(name, seen, opt.openings)
        if opt.build and (not opt.stage or name == opt.stage):
            keys = {t: [k[:-1] for k in v[:3]] for t, v in chosen.items()}
            run.collect(opt.build / "worker", directory, name, bases, keys, opt.workers)
        rows = panel(directory, name, bases, chosen, clocks, hashes, stats)
        if name == "development":
            chosen, grid, lock = tune(rows, bases)
            compare("development.tsv", grid, opt.stage == "development")
            compare("selected.tsv", lock, opt.stage == "development")
        else:
            for row, xs in rows:
                if name != "validation":
                    evaluate(row, xs, chosen, results)
        if opt.stage == name:
            print("verified", name, hashes[-1].strip())
            return
    compare("observations.sha256", "".join(hashes), opt.emit)
    compare("witnesses.tsv", lag.text(stats), opt.emit)
    for name, rows in reports(results, clocks).items():
        if name in ("training.tsv", "shared.tsv") and (opt.build or opt.retrained):
            continue
        compare(name, lag.text(rows), opt.emit)
    if opt.emit or opt.build:
        receipt = "".join(
            f"{run.digest(p)}  {p.name}\n"
            for p in sorted(directory.iterdir())
            if p.name != "records.sha256"
        )
        with (directory / "records.sha256").open("x") as f:
            f.write(receipt)
    print("verified", hashlib.sha256("".join(hashes).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--openings", type=Path, default=HERE)
    parser.add_argument("--stage", choices=("development", "validation"))
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--emit", action="store_true")
    options = parser.parse_args()
    require(not options.stage or options.build, "stage requires build")
    process(options)
