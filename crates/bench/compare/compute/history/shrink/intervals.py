# usage: intervals.py --records DIR [--export DIR] [--boundary]
"""Post hoc interval checks. Keep the frozen comparisons and their variance estimates unchanged."""

import argparse
import csv
import gzip
import io
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import data
import stats
from data import BLIND, BUDGETS, FILES, HERE, audit, oracle, require, text


def continuation(task, q, s, a):
    p, r = oracle.law(task, s, a)
    if s // 2 % 3 == 2:
        return r
    start = 3 * (s // 2 * 2 + 2)
    future = (1 - p) * max(q[start : start + 3]) + p * max(q[start + 3 : start + 6])
    return r + 0.95 * future


def expected(task, rule, probes):
    n = len(probes)
    uniform = data.policy(audit.mix(probes, [1.0] * n))
    fixed = data.policy(audit.mix(probes, data.weights(rule, n)))
    last = probes[-1]
    return st.fmean(
        continuation(task, last, i, b) - continuation(task, last, i, a)
        for i, (a, b) in enumerate(zip(uniform, fixed, strict=True))
    )


def ages(rule, n):
    if rule == "ema25":
        fixed = 3 * (1 - 0.75 ** (n - 1))
    else:
        fixed = (n - 3) / 2
    return (n - 1) / 2, fixed


def verify(folder):
    data.source()
    require(
        data.manifest(folder, FILES) == (HERE / "records.sha256").read_text(),
        "wrong archive",
    )
    return data.roots(HERE / "seeds.tsv")


def boundary(folder):
    """Repeat the two borderline Service comparisons with new bootstrap streams only."""
    seeds = verify(folder)
    with (folder / "selected.tsv").open() as file:
        blend = next(
            float(row["blend"])
            for row in csv.DictReader(file, delimiter="\t")
            if row["task"] == "service" and row["updates"] == "336"
        )
    values = {336: [], 672: []}
    rows = oracle.table("service", "inside")
    for panel in BLIND:
        for short, long in data.read_panel(folder, panel, seeds[panel]):
            if short.job.task != "service":
                continue
            for fit, w in ((short, blend), (long, long.weight)):
                forecast = oracle.score(fit.predictions(w), rows)
                baseline = oracle.score(fit.predictions(1.0), rows)
                values[fit.budget].append(forecast.value - baseline.value)
    require(all(len(v) == 4096 for v in values.values()), "boundary panel size")
    draws = 65536
    tail = int(stats.ALPHA * draws)
    denominator = stats.SCALE * len(values[336])
    yield (
        "task",
        "updates",
        "candidate",
        "reference",
        "bootstrap_seed",
        "draws",
        "lower",
        "upper",
    )
    for seed in (6171, 6172):
        columns = stats.resampled(list(values.values()), draws, seed)
        for budget, samples in zip(values, columns, strict=True):
            samples.sort()
            candidate = "blend" if budget == 336 else "shrink"
            yield (
                "service",
                budget,
                candidate,
                "fixed",
                seed,
                draws,
                samples[tail] / denominator,
                samples[-tail - 1] / denominator,
            )


def inspect(folder):
    roots = verify(folder)
    rules = data.fixed()
    groups = defaultdict(list)
    witnesses = defaultdict(list)
    drift = defaultdict(list)
    for panel in BLIND:
        with gzip.open(folder / f"{panel}.bin.gz", "rb") as raw:
            for job in data.jobs(panel, roots[panel]):
                require(
                    raw.read(data.records.HEADER.size) == data.header(job),
                    "job mismatch",
                )
                for budget in BUDGETS:
                    rule = rules[job.task, budget]
                    k = 6 if rule == "swa7" else 7
                    prefix = 2 * data.MODEL.size + 60 + (k + 1) * data.PAIR.size
                    stride = data.MODEL.size + data.PROBE.size
                    size = prefix + (
                        9 * stride + job.rows * 3 * 4 if job.pair == 0 else 0
                    )
                    payload = raw.read(size)
                    require(len(payload) == size, "truncated fit")
                    fit = data.read_fit(io.BytesIO(payload), job, budget, rule)
                    means = [b[0] for b in fit.blocks]
                    key = job.task, budget, rule
                    drift[key].append((fit.weight, st.fmean(means[-3:])))
                    if job.pair == 0:
                        probes = [
                            data.PROBE.unpack_from(
                                payload, prefix + i * stride + data.MODEL.size
                            )
                            for i in range(9)
                        ]
                    for j, mean in enumerate(means, 9 - k):
                        label = (*key, j)
                        groups[label].append(mean)
                        if job.pair == 0:
                            witnesses[label].extend(
                                (mean, expected(job.task, rule, probes[:j]))
                            )
            require(not raw.read(1), "trailing data")

    rows = [
        (
            "task",
            "updates",
            "rule",
            "checkpoint",
            "uniform_age",
            "fixed_age",
            "n",
            "signal",
            "sd",
            "positive",
            "sample_a",
            "expected_a",
            "sample_b",
            "expected_b",
        )
    ]
    for key, values in groups.items():
        require(len(values) == 4096 and len(witnesses[key]) == 4, "interval group size")
        rows.append(
            (
                *key,
                *ages(*key[-2:]),
                len(values),
                st.fmean(values),
                st.stdev(values),
                sum(v > 0 for v in values),
                *witnesses[key],
            )
        )
    late = [
        (
            "task",
            "updates",
            "rule",
            "positive",
            "last_three_nonpositive",
            "mean_fraction_on_reversal",
        )
    ]
    for key, items in drift.items():
        active = [(w, m) for w, m in items if w > 0.0]
        reversal = [w for w, m in active if m <= 0.0]
        late.append(
            (
                *key,
                len(active),
                len(reversal),
                math.fsum(reversal) / len(reversal) if reversal else "-",
            )
        )
    return {"intervals.tsv": text(rows), "drift.tsv": text(late)}


def main():
    parser = argparse.ArgumentParser(
        usage="intervals.py --records DIR [--export DIR] [--boundary]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--boundary", action="store_true")
    args = parser.parse_args()
    try:
        tables = (
            {"boundary.tsv": text(boundary(args.records))}
            if args.boundary
            else inspect(args.records)
        )
        for name, content in tables.items():
            if args.export:
                with (args.export / name).open("x") as file:
                    file.write(content)
            else:
                require(
                    content == (HERE / name).read_text(),
                    f"changed post hoc table {name}",
                )
    except (OSError, EOFError, ValueError) as exc:
        parser.error(str(exc))
    print("Post hoc interval checks complete.")


if __name__ == "__main__":
    main()
