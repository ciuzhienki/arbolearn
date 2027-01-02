# usage: python3 -BS audit.py --records DIR
"""Replay all four panels, refit every selector, and verify the paired tests."""

import argparse
import csv
import hashlib
import lzma
import math
import statistics as st
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

from design import (
    HERE,
    HORIZONS,
    choices_table,
    panels,
    require,
    row,
    select,
    selected_table,
    tune,
    variants,
)
from reconstruct import BONUS, WINDOW, choose, history
from replay import score
from trust.review import gate

ERROR = 0.025 / 64
Z = st.NormalDist().inv_cdf(1 - ERROR)


@lru_cache
def upper(losses):
    """Invert the binomial lower tail in each stratum of 384 histories."""
    require(0 <= losses <= 384, "severe loss count")
    if losses == 384:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(54):
        p = (lo + hi) / 2
        tail = math.fsum(
            math.comb(384, i) * p**i * (1 - p) ** (384 - i) for i in range(losses + 1)
        )
        if tail > ERROR:
            lo = p
        else:
            hi = p
    return hi


def balanced(seeds, expected=None):
    if expected is not None:
        require(seeds == expected, "panel identity or order")
    require(len(seeds) == len(set(seeds)) == 768, "distinct histories")
    for panel in (seeds[:384], seeds[384:]):
        require(panel == list(range(panel[0], panel[0] + 384)), "history order")
        require(Counter(s % 2 for s in panel) == {0: 192, 1: 192}, "quality balance")


def contrast(condition, name, control, runs):
    h, layout, _ = condition
    balanced([seed for seed, _ in runs])
    superiority = (
        layout == "same"
        if name == "target"
        else name != "practice" and layout == "move"
    )
    margin = 0 if superiority else -0.5 / h
    diffs, tapes, strata = [], [], [[], []]
    for seed, outcomes in runs:
        a, b = outcomes["evidence"], outcomes[control]
        d = a.total - b.total
        strata[seed % 2].append(d)
        diffs.append(d / (8 * h))
        tapes.extend(x - y for x, y in zip(a.tapes, b.tapes, strict=True))
    mean = st.fmean(diffs)
    variances = [st.variance(x) for x in strata]
    se = math.sqrt(sum(variances) / 384) / (2 * 8 * h)
    lo, hi = mean - Z * se, mean + Z * se
    a, b = st.fmean(diffs[:384]), st.fmean(diffs[384:])
    losses = [sum(total < -12 * 8 for total in x) for x in strata]
    bounds = [upper(k) for k in losses]
    return row(
        *condition,
        name,
        control,
        margin,
        mean,
        lo,
        hi,
        a,
        b,
        *(st.fmean(x) / (8 * h) for x in strata),
        st.median(diffs),
        sum(d != 0 for d in diffs),
        *(int(v == 0) for v in variances),
        se,
        sum(d > 0 for d in diffs),
        diffs.count(0),
        sum(d < 0 for d in diffs),
        min(diffs),
        min(tapes),
        sum(d < -12 for d in tapes),
        *losses,
        *bounds,
        int(gate(lo, se, a, b, margin, not any(tapes))),
        int(max(bounds) < 0.05),
    )


def decisions(pairs):
    """Each setting needs all primary checks and its own secondary checks."""
    tests = list(csv.DictReader(pairs.splitlines(), delimiter="\t"))
    controls = ("quarter", "target", "selected", "practice")
    keys = {(int(t["horizon"]), t["map"], t["guard"], t["comparison"]) for t in tests}
    require(
        len(tests) == 32
        and keys
        == set(product(HORIZONS, ("same", "move"), ("steady", "change"), controls)),
        "decision family",
    )
    out = row("setting", "checks", "mean_pass", "tail_pass", "joint_pass", "accept")
    for setting, needed in (
        ("primary", {"quarter"}),
        ("reuse", {"quarter", "target", "selected"}),
        ("scratch", {"quarter", "practice"}),
    ):
        keep = [t for t in tests if t["comparison"] in needed]
        mean = sum(t["mean_gate"] == "1" for t in keep)
        tail = sum(t["tail_gate"] == "1" for t in keep)
        joint = sum(t["mean_gate"] == t["tail_gate"] == "1" for t in keep)
        out += row(setting, len(keep), mean, tail, joint, int(joint == len(keep)))
    return out


def results(data, choices, selected, panels):
    require(
        set(data) == set(product(HORIZONS, ("same", "move"), ("steady", "change"))),
        "incomplete conditions",
    )
    summary = row(
        "horizon",
        "map",
        "guard",
        "panel",
        "policy",
        "config",
        "histories",
        "return",
        "delivery",
        "first",
        "middle",
        "last",
        "setup_reuse",
        "setup_demos",
        "setup_new",
        "play",
        "scores",
    )
    pairs = row(
        "horizon",
        "map",
        "guard",
        "comparison",
        "policy",
        "margin",
        "delta",
        "lower",
        "upper",
        "a",
        "b",
        "high",
        "low",
        "median",
        "nonzero",
        "high_constant",
        "low_constant",
        "se",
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
    require([p[0] for p in panels] == ["a", "b"], "panel names")
    order = [seed for _, start, n in panels for seed in range(start, start + n)]
    for condition, runs in data.items():
        balanced([seed for seed, _ in runs], order)
        h = condition[0]
        for label in ("quarter", "target", "selected", "practice"):
            control = selected[h] if label == "selected" else label
            pairs += contrast(condition, label, control, runs)
        for name, k in variants("a", h, choices, selected):
            setup = {"target": (98,) * 3, "practice": (266,) * 3}.get(
                name, (98, 196, 268)
            )
            for panel, group in (("a", runs[:384]), ("b", runs[384:]), ("both", runs)):
                values = [trial[name] for _, trial in group]
                n = len(values) * 8 * h
                summary += row(
                    *condition,
                    panel,
                    name,
                    k,
                    len(values),
                    sum(r.total for r in values) / n,
                    1 - sum(r.misses for r in values) / n,
                    *(3 * sum(r.thirds[i] for r in values) / n for i in range(3)),
                    *setup,
                    3 * h,
                    8 * h,
                )
    return {
        "summary.tsv": summary,
        "contrasts.tsv": pairs,
        "decisions.tsv": decisions(pairs),
    }


def check(fields, case, h, menu):
    require(fields[:10] == case.prefix, "source or setup accounting")
    trial = {}
    for (name, k), field in zip(menu, fields[10:], strict=True):
        expected = "".join(
            str(i)
            for start in range(0, h * 8, h)
            for i in choose(case.given, name, k, case.stages[start : start + h])
        )
        require(field.rsplit(",", 1)[-1] == expected, f"policy {name}.{k}")
        trial[name, k] = score(field, case.stages, h)
    return trial


def read(path, panel, choices, selected, data):
    split, first, n = panel
    blind = split in ("a", "b")
    menus = {h: variants(split, h, choices, selected) for h in HORIZONS}
    digest = hashlib.sha256()
    totals = {h: Counter() for h in HORIZONS}
    with lzma.open(path, "rb") as stream:
        for seed in range(first, first + n):
            for case in history(seed, blind):
                raw = stream.readline()
                digest.update(raw)
                h = int(case.prefix[1])
                try:
                    require(raw.endswith(b"\n"), "truncated record")
                    trial = check(
                        raw[:-1].decode("ascii").split("\t"), case, h, menus[h]
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"{split} {seed} {case.prefix[1:4]} {exc}"
                    ) from exc
                for key, result in trial.items():
                    totals[h][key] += result.total
                if blind:
                    data[h, *case.prefix[2:4]].append(
                        (seed, {name: value for (name, _), value in trial.items()})
                    )
        require(not stream.read(1), "extra records")
    return totals, f"{digest.hexdigest()}  {split}.tsv\n"


def audit(records, stage="all"):
    runs = panels(stage)
    missing = [
        f"{s}.tsv.xz" for s, _, _ in runs if not (records / f"{s}.tsv.xz").is_file()
    ]
    require(not missing, "missing matched records " + ", ".join(missing))
    choices, selected, tables = {}, {}, {}
    data = defaultdict(list)
    grid = row(
        "panel",
        "horizon",
        "policy",
        "config",
        "window",
        "bonus",
        "window_edge",
        "bonus_edge",
        "return",
    )
    costs = row("panel", "histories", "setup", "policy", "decisions", "play", "scores")
    streams = ""
    for panel in runs:
        split, _, n = panel
        totals, digest = read(
            records / f"{split}.tsv.xz", panel, choices, selected, data
        )
        streams += digest
        pilot = split in ("develop", "validate")
        decisions = Counter()
        for h in HORIZONS:
            steps = n * (6 if pilot else 4) * 8 * h
            for (name, k), total in totals[h].items():
                decisions[name] += steps
                if pilot:
                    grid += row(
                        split,
                        h,
                        name,
                        k,
                        WINDOW[k // 3],
                        BONUS[k % 3],
                        int(k // 3 != 1),
                        int(k % 3 != 1),
                        total / steps,
                    )
        costs += row(split, n, 436 * n, "shared", 0, 0, 0)
        for name, d in decisions.items():
            costs += row(split, n, 0, name, d, 3 * d, 8 * d)
        if split == "develop":
            choices = tune(totals)
            table = choices_table(choices)
            if stage != "develop":
                require(
                    table == (HERE / "development.tsv").read_text(),
                    "development freeze",
                )
            tables["development.tsv"] = table
        if split == "validate":
            selected = select(
                {
                    h: {name: total for (name, _), total in totals[h].items()}
                    for h in HORIZONS
                }
            )
            table = selected_table(selected)
            if stage == "all":
                require(
                    table == (HERE / "selection.tsv").read_text(), "selection freeze"
                )
            tables["selection.tsv"] = table
    tables.update({"grid.tsv": grid, "costs.tsv": costs, "streams.sha256": streams})
    if stage == "all":
        tables.update(results(data, choices, selected, runs[2:]))
    return tables


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS audit.py --records DIR [--summaries NEW_DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summaries", type=Path)
    parser.add_argument(
        "--stage", choices=("develop", "validate", "all"), default="all"
    )
    args = parser.parse_args()
    if args.stage != "all" and not args.summaries:
        parser.error("a partial run needs its own output directory")
    try:
        tables = audit(args.records, args.stage)
        if args.summaries:
            args.summaries.mkdir(parents=True, exist_ok=False)
            for name, table in tables.items():
                (args.summaries / name).write_bytes(table.encode())
            print(f"Wrote {args.stage} matched tables")
        else:
            for name, table in tables.items():
                require(
                    (HERE / name).read_bytes() == table.encode(),
                    f"summary mismatch in {name}",
                )
            print("Verified replay and all 32 comparisons. Policy decisions follow.")
            print(tables["decisions.tsv"], end="")
    except (OSError, ValueError, EOFError, lzma.LZMAError) as error:
        raise SystemExit(f"Matched audit failed. {error}") from error


if __name__ == "__main__":
    main()
