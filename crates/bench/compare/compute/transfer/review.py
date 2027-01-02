# usage: python3 -BS review.py --records DIR [--summaries NEW_DIR [--pilot]]
"""Verify the archived transfer trials or write fresh statistical tables."""

import argparse
import hashlib
import lzma
import math
import statistics as st
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

from collect import HERE, panels, verify
from replay import BONUSES, COSTS, MENUS, WINDOWS, cases, check, choices, require

CONTROLS = (
    "fixed_primitive",
    "fixed_terminal",
    "fixed_direct",
    "fixed_full",
    "mix_primitive",
    "mix_terminal",
    "mix_direct",
    "mix_single",
    "mix_ties",
)
Z = st.NormalDist().inv_cdf(1 - 0.05 / (2 * 54))
HORIZONS = (12, 48)
LAWS = ("stable", "drift", "shift")


@lru_cache
def bound(losses, n):
    """Invert the lower binomial tail for a one-sided confidence bound."""
    if losses == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(54):
        p = (lo + hi) / 2
        cdf = math.fsum(
            math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(losses + 1)
        )
        if cdf > 0.05 / 108:
            lo = p
        else:
            hi = p
    return hi


def contrast(deltas):
    mean = st.fmean(deltas)
    margin = Z * st.stdev(deltas) / math.sqrt(len(deltas))
    return mean, mean - margin, mean + margin, bool(margin and mean > margin)


def row(*values):
    return (
        "\t".join(f"{x:.7f}" if isinstance(x, float) else str(x) for x in values) + "\n"
    )


def tune(validation):
    chosen = {}
    table = row("horizon", "menu", "window", "bonus", "validation_return")
    for h in HORIZONS:
        for name in MENUS:
            candidates = [key for key in choices() if key[0] == name and key[1]]
            best = max(candidates, key=validation[h].__getitem__)
            chosen[h, "fixed_" + name] = best
            table += row(h, *best, validation[h][best] / (128 * 2 * 8 * h))
        bonus = chosen[h, "fixed_full"][2]
        for name in MENUS:
            chosen[h, "mix_" + name] = (name, 0, bonus)
    return chosen, table


def paired(h, law, label, pairs):
    deltas = [(x.total - y.total) / (8 * h) for x, y in pairs]
    mean, low, high, improved = contrast(deltas)
    a, b = st.fmean(deltas[:256]), st.fmean(deltas[256:])
    tails = [sum(x < -1 for x in deltas[i::2]) for i in range(2)]
    upper = [bound(x, 256) for x in tails]
    worst = deltas.index(min(deltas))
    tapes = [
        (x - y) / h for l, r in pairs for x, y in zip(l.tapes, r.tapes, strict=True)
    ]
    phases = [
        st.fmean((l.thirds[k] - r.thirds[k]) * 3 / (8 * h) for l, r in pairs)
        for k in range(3)
    ]
    return row(
        law,
        h,
        label,
        mean,
        low,
        high,
        a,
        b,
        st.fmean(deltas[::2]),
        st.fmean(deltas[1::2]),
        sum(x > 0 for x in deltas),
        deltas.count(0),
        sum(x < 0 for x in deltas),
        min(deltas),
        "ab"[worst // 256],
        worst % 256,
        *tails,
        *upper,
        min(tapes),
        sum(x < -1 for x in tapes),
        *phases,
        int(improved and min(a, b) > 0),
        int(max(upper) < 0.05),
    )


def describe(label, h, law, panel, config, results):
    n = len(results)
    stages = n * 8 * h
    totals = [sum(data) for data in zip(*(r.thirds for r in results), strict=True)]
    misses = sum(r.misses for r in results)
    forecasts = 1 if config[1] else 3
    return row(
        panel,
        law,
        h,
        label,
        *config[1:],
        n,
        sum(r.total for r in results) / stages,
        sum(r.wins for r in results) / stages,
        misses / stages,
        *(3 * value / stages for value in totals),
        COSTS[config[0]],
        3 * h,
        8 * h,
        forecasts * h,
        forecasts * (stages - misses) / (n * 8),
    )


def blind_tables(saved, chosen):
    outcomes = row(
        "panel",
        "law",
        "horizon",
        "policy",
        "window",
        "bonus",
        "histories",
        "return",
        "free",
        "miss",
        "first",
        "middle",
        "last",
        "setup",
        "play",
        "scores",
        "forecasts",
        "forecast_updates",
    )
    tests = row(
        "law",
        "horizon",
        "control",
        "delta",
        "lower",
        "upper",
        "a",
        "b",
        "high",
        "low",
        "wins",
        "ties",
        "losses",
        "worst",
        "panel",
        "offset",
        "high_severe",
        "low_severe",
        "high_bound",
        "low_bound",
        "worst_tape",
        "severe_tapes",
        "first",
        "middle",
        "last",
        "mean_gate",
        "tail_gate",
    )
    for law, h in product(LAWS, HORIZONS):
        data = saved[law, h]
        for label, results in data.items():
            require(len(results) == 512, "blind sample size")
            for panel, rows in [
                ("a", results[:256]),
                ("b", results[256:]),
                ("both", results),
            ]:
                outcomes += describe(label, h, law, panel, chosen[h, label], rows)
        for label in CONTROLS:
            pairs = list(zip(data["mix_full"], data[label], strict=True))
            tests += paired(h, law, label, pairs)
    return {"summary.tsv": outcomes, "contrasts.tsv": tests}


def process(path, split, first, n, validation, saved, chosen):
    totals = defaultdict(Counter)
    counts = defaultdict(list)
    digest = hashlib.sha256()
    with lzma.open(path, "rb") as stream:
        for seed in range(first, first + n):
            for case in cases(seed, split in ("a", "b")):
                raw = stream.readline()
                digest.update(raw)
                law, h = case.prefix[1], int(case.prefix[2])
                try:
                    require(raw.endswith(b"\n"), "truncated stream")
                    results = check(raw[:-1].decode("ascii").split("\t"), case)
                except ValueError as error:
                    raise ValueError(f"{split} {seed} {law} {h} {error}") from error
                if h == 12:
                    counts[law, seed % 2].append(case.counts)
                for key, result in results.items():
                    totals[law, h][key] += result.total
                    if split == "validate":
                        validation[h][key] += result.total
                for (budget, label), key in chosen.items():
                    if h == budget:
                        saved[law, h][label].append(results[key])
        require(not stream.read(1), f"extra records in {split}")
    grid, fits = "", ""
    for (law, h), data in totals.items():
        for menu in MENUS:
            values = [
                data[menu, w, c] / (n * 8 * h) for w, c in product(WINDOWS, BONUSES)
            ]
            grid += row(split, law, h, menu, *values)
    for (law, level), group in counts.items():
        fits += row(
            split, law, (90, 35)[level], len(group), *map(sum, zip(*group, strict=True))
        )
    return grid, fits, f"{digest.hexdigest()}  {split}.tsv\n"


def review(records, pilot=False):
    runs = panels(pilot)
    missing = [
        f"{name}.tsv.xz"
        for name, _, _ in runs
        if not (records / f"{name}.tsv.xz").is_file()
    ]
    require(not missing, "missing transfer records " + ", ".join(missing))
    grid = row(
        "panel",
        "law",
        "horizon",
        "menu",
        *(f"w{w}_c{c}" for w, c in product(WINDOWS, BONUSES)),
    )
    fits = row(
        "panel",
        "law",
        "instructor",
        "histories",
        "teacher_hits",
        "learner_hits",
        "random_hits",
        "empty",
        "one",
        "two",
        "positive_changed",
        "abstained",
        "wrong",
        "transferred",
        "paying",
    )
    saved = defaultdict(lambda: defaultdict(list))
    validation = defaultdict(Counter)
    chosen, settings, streams = {}, "", ""
    for split, first, n in runs:
        matrix, libraries, digest = process(
            records / f"{split}.tsv.xz", split, first, n, validation, saved, chosen
        )
        grid += matrix
        fits += libraries
        streams += digest
        if split == "validate":
            chosen, settings = tune(validation)
            if not pilot:
                require(
                    settings == (HERE / "selection.tsv").read_text(), "frozen controls"
                )
    tables = {
        "selection.tsv": settings,
        "grid.tsv": grid,
        "discovery.tsv": fits,
        "streams.sha256": streams,
    }
    if not pilot:
        tables.update(blind_tables(saved, chosen))
    return tables


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS review.py --records DIR [--summaries NEW_DIR [--pilot]]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summaries", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.pilot and not args.summaries:
        parser.error("--pilot needs a new directory for summaries")
    try:
        verify("protocol.sha256")
        tables = review(args.records, args.pilot)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
            for name, text in tables.items():
                (args.summaries / name).write_bytes(text.encode())
            print("Wrote pilot tables" if args.pilot else "Wrote full transfer tables")
        else:
            for name, text in tables.items():
                require(
                    (HERE / name).read_bytes() == text.encode(),
                    f"table mismatch in {name}",
                )
            print("Verified transfer records, choices, and all 54 comparisons")
    except (OSError, ValueError, EOFError, lzma.LZMAError) as error:
        raise SystemExit(f"Transfer review failed. {error}") from error


if __name__ == "__main__":
    main()
