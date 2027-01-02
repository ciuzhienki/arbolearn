"""Check which budget disagreements survive deleting tree terms or pooling data.

Read the two action-cross files. Each summary row takes the long policy on
the indicated fits and the short policy elsewhere. Use --pairs to inspect
the recovered payment counts on each Contracts disagreement.
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import action_cross as archive
from action_cross import EPS, GAMMA, require

DRAWS = 16
UNIT = GAMMA / ((1 - GAMMA) * DRAWS)


def margin(row):
    """Smallest fitted gap when retaining any subset of the three tree terms."""
    require(row.n_short > 0, "missing short action on the long tree")
    terms = (row.predictions, row.choices, row.chance)
    return row.fit_gap + math.fsum(min(0, x) for x in terms)


def count(value):
    hits = round(value / UNIT)
    require(
        0 <= hits <= DRAWS and abs(value - UNIT * hits) <= EPS,
        "impossible fitted payment count",
    )
    return hits


def payments(model_j8, row):
    """Recover A counts and the difference in B counts without truth or seeds."""
    require(min(row.n_short, row.n_long) > 0, "missing visit")
    require(abs(row.choices) + abs(row.chance) <= EPS, "expected forced chains")
    a_short = count(model_j8)
    a_long = count(model_j8 + row.fit_gap)

    def weight(n):
        return (1 - GAMMA**n) / (n * (1 - GAMMA))

    # The two actions can have different depths. Retain every pair of
    # integer counts consistent with the archived prediction contrast.
    short, long = weight(row.n_short), weight(row.n_long)
    differences = set()
    for b_short in range(DRAWS + 1):
        for b_long in range(DRAWS + 1):
            prediction = long * (b_long - a_long) - short * (b_short - a_short)
            if abs(UNIT * prediction - row.predictions) <= EPS:
                differences.add(b_long - b_short)
    require(len(differences) == 1, "missing or ambiguous critic count difference")
    return a_short, a_long, differences.pop()


def summarize(panel, task, fits):
    names = ["changed", "all_subsets"]
    if task == "Contracts":
        names.extend(["fewer", "equal", "more"])
    for name in names:
        # Keep every fit in the denominator, including identical policies.
        gain = archive.summarize(
            {s: [d if name in tags else 0.0] for s, (d, tags) in fits.items()}
        )
        effect = archive.summarize(
            {s: [0.0 if name in tags else -d] for s, (d, tags) in fits.items()}
        )
        yield {
            "panel": panel,
            "task": task,
            "cohort": name,
            "fits": len(fits),
            "selected": sum(name in tags for _, tags in fits.values()),
            "wins": gain["positive"],
            "losses": gain["negative"],
            "mean_vs_short": gain["mean"],
            "downside": abs(gain["negative_per_fit"]),
            "mean_vs_long": effect["mean"],
            "se_vs_long": effect["se"],
        }


def analyze(cases, states):
    # Validate the full archive, including missing fits, duplicate rows,
    # horizon errors and the reconstruction of both tree and policy gaps.
    archive.analyze(cases, states)
    cases.seek(0)
    states.seek(0)
    rows = defaultdict(list)
    for key, row in archive.records(states, archive.STATE):
        rows[key].append(row)

    panels = defaultdict(dict)
    pairs = []
    for key, fit in archive.records(cases, archive.FIT):
        panel, task, seed = key
        tags = set()
        gain = fit.j128 - fit.j8
        panels[panel, task][seed] = (gain, tags)
        if not fit.changed:
            continue
        try:
            tags.add("changed")
            require(fit.missing == 0, "unvisited comparison")
            if all(margin(row) > EPS for row in rows[key]):
                tags.add("all_subsets")
            if task != "Contracts":
                continue
            [row] = rows[key]
            a_short, a_long, b_gap = payments(fit.model_j8, row)
            gap = a_long - a_short + b_gap
            tags.add("equal" if gap == 0 else "more" if gap > 0 else "fewer")
            pairs.append(
                {
                    "panel": panel,
                    "seed": seed,
                    "short": row.short,
                    "long": row.long,
                    "n_short": row.n_short,
                    "n_long": row.n_long,
                    "a_short": a_short,
                    "a_long": a_long,
                    "b_gap": b_gap,
                    "pooled_gap": gap,
                    "actual_gain": gain,
                }
            )
        except ValueError as exc:
            raise ValueError(f"{task} {seed}: {exc}") from exc
    output = []
    for key in sorted(panels):
        output.extend(summarize(*key, panels[key]))
    return output, pairs


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path)
    cli.add_argument("states", type=Path)
    cli.add_argument("--pairs", action="store_true")
    args = cli.parse_args(argv)
    try:
        with (
            args.cases.open(encoding="utf-8", newline="") as cases,
            args.states.open(encoding="utf-8", newline="") as states,
        ):
            summary, pairs = analyze(cases, states)
        table = pairs if args.pairs else summary
        require(table, "no Contracts disagreements")
    except (ValueError, OSError, OverflowError, csv.Error) as exc:
        cli.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    main()
