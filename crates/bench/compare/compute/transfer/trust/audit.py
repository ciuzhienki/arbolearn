# usage: python3 -BS audit.py --records DIR [--supplements NEW_DIR]
"""Verify the frozen trust tables and post-study comparisons on their original histories."""

import argparse
import csv
import lzma
import math
import statistics as st
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from reconstruct import BONUS, WINDOW, require, variants
from repeat import HERE, panels
from replay import END, Draw
from review import HORIZONS, blind_tables, read, review, row


def balance(seeds):
    """Check the denominators used by the frozen loss bounds before computing them."""
    require(len(seeds) == len(set(seeds)) == 768, "distinct histories")
    require(
        Counter(seed % 2 for seed in seeds) == {0: 384, 1: 384}, "instructor counts"
    )
    for panel in (seeds[:384], seeds[384:]):
        require(
            sum(seed % 2 for seed in panel) == 192, "instructor counts within panel"
        )


def labels(h, settings):
    """Find the two Evidence configurations using only development choices."""
    common, practice, chosen = settings[h]
    names = {
        k: name
        for name, (method, k) in variants(settings, h).items()
        if method == "evidence"
    }
    require(
        practice in names and chosen in names and common in names,
        "guard windows differ",
    )
    return names[chosen], names[practice]


def effort(plans, goal, h):
    require(len(plans) == 8 * h, "action count")
    return sum(
        goal not in plans[i : i + h] for i in range(0, len(plans), h)
    ), plans.count(goal)


def attempts(records, panels, settings):
    """Inspect intended actions before flips, which can deliver a player to another destination."""
    aimed = {}
    for split, _, _ in panels:
        with lzma.open(records / f"{split}.tsv.xz", "rt", encoding="ascii") as stream:
            for line in stream:
                seed, h, layout, guard, *data = line.rstrip("\n").split("\t")
                if layout != "move":
                    continue
                seed, h = int(seed), int(h)
                rng = Draw(seed)
                rng.graph()
                routes, _ = rng.graph()
                (goal,) = (str(i) for i, p in enumerate(routes) if END[p] == "E")
                key = seed, h, guard
                require(key not in aimed, "duplicate history")
                aimed[key] = {
                    name: effort(field.rsplit(",", 1)[-1], goal, h)
                    for name, field in zip(variants(settings, h), data[6:], strict=True)
                }
    return aimed


def support(condition, runs, settings, selected, aimed):
    h, _, guard = condition
    chosen, _ = labels(h, settings)
    output = ""
    for policy, name in [
        ("target", "target"),
        ("fixed", selected[h]),
        ("evidence", "evidence"),
        ("chosen", chosen),
        ("practice", "practice"),
    ]:
        for n, group in enumerate(("0", "1", "2+")):
            block = [
                (seed, trial[name])
                for seed, trial in runs
                if min(trial[name].support, 2) == n
            ]
            if not block:
                continue
            untried, attempts = map(
                sum,
                zip(*(aimed[seed, h, guard][name] for seed, _ in block), strict=True),
            )
            tapes = len(block) * 8
            output += row(
                h,
                guard,
                policy,
                group,
                len(block),
                sum(v.result.total for _, v in block) / (tapes * h),
                untried / tapes,
                attempts / tapes,
                sum(v.never for _, v in block) / tapes,
                sum(v.first for _, v in block) / tapes,
                sum(v.repeats for _, v in block) / tapes,
            )
    return output


def sensitivity(condition, runs, settings):
    h, _, _ = condition
    chosen, matched = labels(h, settings)
    configs = variants(settings, h)
    output = ""
    for comparison, left, right in (
        ("chosen", chosen, "evidence"),
        ("matched", matched, "practice"),
    ):
        a, b = (configs[k][1] for k in (left, right))
        values = [(x[left].result.total, x[right].result.total) for _, x in runs]
        diffs = [(x - y) / (8 * h) for x, y in values]
        mean = st.fmean(diffs)
        # These intervals describe the 16 supplemental pairs. No original decision uses them.
        margin = (
            st.NormalDist().inv_cdf(1 - 0.05 / 32)
            * st.stdev(diffs)
            / math.sqrt(len(values))
        )
        output += row(
            *condition,
            comparison,
            WINDOW[a // 3],
            BONUS[a % 3],
            BONUS[b % 3],
            *(st.fmean(group) / (8 * h) for group in zip(*values, strict=True)),
            mean,
            mean - margin if margin else "-",
            mean + margin if margin else "-",
            sum(x > 0 for x in diffs),
            diffs.count(0),
            sum(x < 0 for x in diffs),
            sum(x - y < -96 for x, y in values),
            min(diffs),
        )
    return output


def audit(records):
    runs = panels()
    missing = [
        name for name, _, _ in runs if not (records / f"{name}.tsv.xz").is_file()
    ]
    require(
        not missing,
        "missing trust records " + ", ".join(f"{n}.tsv.xz" for n in missing),
    )
    tables = review(records, "validate")
    settings = {
        int(h): tuple(map(int, rest))
        for h, *rest in csv.reader(
            tables["development.tsv"].splitlines()[1:], delimiter="\t"
        )
    }
    selected = {
        int(h): name
        for h, name in csv.reader(
            tables["selection.tsv"].splitlines()[1:], delimiter="\t"
        )
    }
    require(
        tables["selection.tsv"] == (HERE / "selection.tsv").read_text(),
        "validation freeze",
    )
    data = defaultdict(list)
    for label, start, n in runs[2:]:
        _, digest = read(records / f"{label}.tsv.xz", label, start, n, settings, data)
        tables["streams.sha256"] += digest
    require(
        set(data) == set(product(HORIZONS, ("same", "move"), ("steady", "change"))),
        "conditions",
    )
    for observations in data.values():
        balance([seed for seed, _ in observations])
    tables.update(blind_tables(data, settings, selected))
    for name, table in tables.items():
        require(
            table.encode() == (HERE / name).read_bytes(), f"table mismatch in {name}"
        )
    aimed = attempts(records, runs[2:], settings)
    signals = row(
        "horizon",
        "guard",
        "policy",
        "source_e_attempts",
        "histories",
        "return",
        "never_aimed_e",
        "attempts_e",
        "never_delivered_e",
        "first_e",
        "repeated_b",
    )
    changes = row(
        "horizon",
        "map",
        "guard",
        "comparison",
        "window",
        "left_bonus",
        "right_bonus",
        "left_return",
        "right_return",
        "delta",
        "lower",
        "upper",
        "wins",
        "ties",
        "losses",
        "severe",
        "worst",
    )
    for condition, observations in data.items():
        if condition[1] == "move":
            signals += support(condition, observations, settings, selected, aimed)
        changes += sensitivity(condition, observations, settings)
    return {"destinations.tsv": signals, "sensitivity.tsv": changes}


def main():
    parser = argparse.ArgumentParser(
        usage="python3 -BS audit.py --records DIR [--supplements NEW_DIR]"
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--supplements", type=Path)
    args = parser.parse_args()
    try:
        tables = audit(args.records)
        if args.supplements:
            args.supplements.mkdir(parents=True, exist_ok=False)
            for name, table in tables.items():
                (args.supplements / name).write_bytes(table.encode())
            print("Verified frozen tables and wrote supplemental trust results")
        else:
            for name, table in tables.items():
                require(
                    table.encode() == (HERE / name).read_bytes(),
                    f"table mismatch in {name}",
                )
            print(
                "Verified all trust decisions, 40 registered comparisons, and supplemental tables"
            )
    except (ValueError, OSError, EOFError, lzma.LZMAError) as error:
        raise SystemExit(f"Trust audit failed. {error}") from error


if __name__ == "__main__":
    main()
