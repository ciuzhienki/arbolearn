# usage: python3 -BS review.py --records DIR [--summaries NEW_DIR [--stage develop|validate|all]]
"""Audit destination trust, including all eight paired tapes at each horizon."""

import argparse
import hashlib
import lzma
import math
import statistics as st
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

from reconstruct import FIXED, check, history, require, variants
from repeat import HERE, panels

HORIZONS = (12, 48)
Z = st.NormalDist().inv_cdf(1 - 0.05 / 80)


def row(*values):
    return (
        "\t".join(f"{x:.7f}" if isinstance(x, float) else str(x) for x in values) + "\n"
    )


@lru_cache
def exact_upper(losses):
    if losses == 384:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(54):
        p = (low + high) / 2
        tail = math.fsum(
            math.comb(384, i) * p**i * (1 - p) ** (384 - i) for i in range(losses + 1)
        )
        if tail > 0.05 / 80:
            low = p
        else:
            high = p
    return high


@lru_cache
def median_rank():
    total = 0
    for i in range(384):
        total += math.comb(768, i)
        if total * 1600 > 2**768:
            return i
    raise ValueError("median tail")


def median_range(values):
    ordered = sorted(values)
    k = median_rank()
    return ordered[k], ordered[-k - 1]


def gate(lower, se, a, b, margin, tied):
    return min(lower, a, b) > margin and (se > 0 or (margin < 0 and tied))


def paired(condition, name, strata):
    h, layout, _ = condition
    margin = -0.5 / h
    if name == "target":
        if layout == "same":
            margin = 0
    elif name != "practice" and layout == "move":
        margin = 0
    values = []
    tapes = []
    severe = [0, 0]
    for seed, x, y in strata:
        delta = x.total - y.total
        values.append(delta / (8 * h))
        severe[seed % 2] += delta < -12 * 8
        tapes.extend(a - b for a, b in zip(x.tapes, y.tapes, strict=True))
    require(len(values) == 768, "history count")
    mean = st.fmean(values)
    se = st.stdev(values) / math.sqrt(768)
    lo, hi = mean - Z * se, mean + Z * se
    limit = [exact_upper(k) for k in severe]
    a, b = st.fmean(values[:384]), st.fmean(values[384:])
    ok = gate(lo, se, a, b, margin, not any(tapes))
    return row(
        *condition,
        name,
        margin,
        mean,
        lo,
        hi,
        a,
        b,
        st.median(values),
        *median_range(values),
        sum(x > 0 for x in values),
        values.count(0),
        sum(x < 0 for x in values),
        min(values),
        min(tapes),
        sum(x < -12 for x in tapes),
        *severe,
        *limit,
        int(ok),
        int(max(limit) < 0.05),
    )


def describe(condition, name, panel, values, settings):
    h, layout, _ = condition
    n = len(values)
    results = [v.result for v in values]
    total = 8 * n * h
    cost = {"target": 98, "practice": 266}.get(name, 268)
    config = variants(settings, h)[name][1]
    return row(
        *condition,
        panel,
        name,
        config,
        n,
        sum(r.total for r in results) / total,
        sum(r.wins for r in results) / total,
        1 - sum(r.misses for r in results) / total,
        *(3 * sum(r.thirds[i] for r in results) / total for i in range(3)),
        cost,
        3 * h,
        8 * h,
        *(
            st.fmean(getattr(v, key) for v in values) / 8 if layout == "move" else "-"
            for key in ("first", "never", "repeats")
        ),
    )


def blind_tables(data, settings, selected):
    summary = row(
        "horizon",
        "map",
        "guard",
        "panel",
        "policy",
        "config",
        "histories",
        "return",
        "free",
        "delivery",
        "first",
        "middle",
        "last",
        "setup",
        "play",
        "scores",
        "first_e",
        "never_e",
        "repeated_b",
    )
    contrasts = row(
        "horizon",
        "map",
        "guard",
        "control",
        "margin",
        "delta",
        "lower",
        "upper",
        "a",
        "b",
        "median",
        "median_low",
        "median_high",
        "wins",
        "ties",
        "losses",
        "worst",
        "worst_tape_total",
        "severe_tapes",
        "high_severe",
        "low_severe",
        "high_bound",
        "low_bound",
        "mean_gate",
        "tail_gate",
    )
    support = row(
        "horizon",
        "guard",
        "policy",
        "source_e_attempts",
        "histories",
        "return",
        "first_e",
        "never_e",
        "repeated_b",
    )
    for cond, runs in data.items():
        h, layout, law = cond
        for label in variants(settings, h):
            values = [observed[label] for _, observed in runs]
            for panel, part in (
                ("a", values[:384]),
                ("b", values[384:]),
                ("both", values),
            ):
                summary += describe(cond, label, panel, part, settings)
            if layout == "move" and label in (
                "target",
                "evidence",
                "practice",
                "source",
            ):
                for n in range(3):
                    block = [v for v in values if min(v.support, 2) == n]
                    if block:
                        support += row(
                            h,
                            law,
                            label,
                            ("0", "1", "2+")[n],
                            len(block),
                            st.fmean(v.result.total for v in block) / (8 * h),
                            *(
                                st.fmean(getattr(v, key) for v in block) / 8
                                for key in ("first", "never", "repeats")
                            ),
                        )
        for label in ("target", "fixed", "drop", "slots", "practice"):
            control = selected[h] if label == "fixed" else label
            pairs = [(s, r["evidence"].result, r[control].result) for s, r in runs]
            contrasts += paired(cond, label, pairs)
    return {"summary.tsv": summary, "contrasts.tsv": contrasts, "support.tsv": support}


def tune(scores):
    settings = {}
    table = row("horizon", "target", "practice", "evidence_check")
    for h in HORIZONS:

        def best(method, indices, h=h):
            return max(indices, key=lambda i: scores[h][f"{method}_{i}"])

        target = best("target", range(9))
        practice = best("practice", range(9))
        evidence = best("evidence", [k for k in range(9) if k // 3 == target // 3])
        settings[h] = target, practice, evidence
        table += row(h, *settings[h])
    return settings, table


def read(path, split, start, n, settings, blind):
    digest = hashlib.sha256()
    sums = defaultdict(Counter)
    with lzma.open(path, "rb") as stream:
        for seed in range(start, start + n):
            for case in history(seed, split in ("a", "b")):
                raw = stream.readline()
                digest.update(raw)
                h, layout, law = int(case.prefix[1]), *case.prefix[2:4]
                try:
                    require(raw.endswith(b"\n"), "truncated stream")
                    values = check(raw[:-1].decode("ascii").split("\t"), case, settings)
                except ValueError as error:
                    raise ValueError(
                        f"{split} {seed} {h} {layout} {law} {error}"
                    ) from error
                for name, data in values.items():
                    sums[h][name] += data.result.total
                if split in ("a", "b"):
                    blind[h, layout, law].append((seed, values))
        require(not stream.read(1), f"extra rows in {split}")
    return sums, f"{digest.hexdigest()}  {split}.tsv\n"


def review(records, stage):
    runs = panels(stage)
    missing = [
        f"{p}.tsv.xz" for p, _, _ in runs if not (records / f"{p}.tsv.xz").is_file()
    ]
    require(not missing, "missing trust records " + ", ".join(missing))
    tables = {}
    settings = None
    blind = defaultdict(list)
    grid = row("panel", "horizon", "policy", "config", "return")
    streams = ""
    selected = {}
    for split, start, n in runs:
        totals, digest = read(
            records / f"{split}.tsv.xz", split, start, n, settings, blind
        )
        streams += digest
        if split not in ("develop", "validate"):
            continue
        for h in HORIZONS:
            for name, (_, config) in variants(settings, h).items():
                grid += row(split, h, name, config, totals[h][name] / (8 * h * 6 * n))
        if split == "develop":
            settings, table = tune(totals)
            if stage != "develop":
                require(
                    table == (HERE / "development.tsv").read_text(),
                    "development freeze",
                )
            tables["development.tsv"] = table
        else:
            table = row("horizon", "fixed_mixture")
            for h in HORIZONS:
                selected[h] = max(FIXED, key=totals[h].__getitem__)
                table += row(h, selected[h])
            if stage == "all":
                require(
                    table == (HERE / "selection.tsv").read_text(), "validation freeze"
                )
            tables["selection.tsv"] = table
    tables.update({"grid.tsv": grid, "streams.sha256": streams})
    if stage == "all":
        require(
            set(blind)
            == set(product(HORIZONS, ("same", "move"), ("steady", "change"))),
            "conditions",
        )
        tables.update(blind_tables(blind, settings, selected))
    return tables


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS review.py --records DIR [--summaries NEW_DIR [--stage develop|validate|all]]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summaries", type=Path)
    parser.add_argument(
        "--stage", default="all", choices=("develop", "validate", "all")
    )
    args = parser.parse_args()
    if not args.summaries and args.stage != "all":
        parser.error("a partial run needs its own output directory")
    try:
        tables = review(args.records, args.stage)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
            for name, table in tables.items():
                (args.summaries / name).write_bytes(table.encode())
            print(f"Wrote {args.stage} trust tables")
        else:
            for name, table in tables.items():
                require(
                    (HERE / name).read_bytes() == table.encode(),
                    f"summary mismatch in {name}",
                )
            print("Verified every trust decision, payment, and all 40 comparisons")
    except (OSError, EOFError, ValueError, lzma.LZMAError) as error:
        raise SystemExit(f"Trust review failed. {error}") from error


if __name__ == "__main__":
    main()
