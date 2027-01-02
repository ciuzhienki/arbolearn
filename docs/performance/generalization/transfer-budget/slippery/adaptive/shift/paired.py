"""Paired comparisons with repeated searches nested in source histories."""

import csv
import statistics
import sys
from collections import defaultdict

from collect import REPEATS
from policies import require

SCORES = ("return", "goal", "fall", "reset_return", "reset_goal", "reset_fall")
COSTS = ("probes", "available", "selected")
TOL = 1e-8


def totals(choices, mask, name, cap, rule, repeats=REPEATS):
    rows = [choices[name, i, cap, rule] for i in range(repeats)]
    return [
        *(sum(col) for col in zip(*(r.scores for r in rows), strict=True)),
        sum(r.probes for r in rows) / 37,
        repeats * mask.bit_count(),
        sum(r.commands.count("4") for r in rows),
    ]


def outcomes(deltas):
    wins = sum(x > TOL for x in deltas)
    losses = sum(x < -TOL for x in deltas)
    return wins, len(deltas) - wins - losses, losses


class Comparison:
    def __init__(self, repeats=REPEATS):
        self.repeats = repeats
        self.totals = [0.0] * (2 * (len(SCORES) + len(COSTS)))
        self.pairs = [0, 0, 0]
        self.deltas = defaultdict(list)
        self.same = 0
        self.source = []

    def add(self, history, source, same, left, right, counts):
        self.same += same
        self.source.append(source)
        self.totals = [a + b for a, b in zip(self.totals, left + right, strict=True)]
        self.pairs = [x + y for x, y in zip(self.pairs, counts, strict=True)]
        self.deltas[history].append(
            [(x - y) / self.repeats for x, y in zip(left[:6], right[:6], strict=True)]
        )

    def summary(self):
        n = sum(self.pairs)
        effects = []
        lengths = {len(rows) for rows in self.deltas.values()}
        require(
            len(lengths) == 1 and lengths.pop() * self.repeats * len(self.deltas) == n,
            "unbalanced histories",
        )
        for field in range(len(SCORES)):
            paired = [
                statistics.fmean(row[field] for row in rows)
                for rows in self.deltas.values()
            ]
            if field == 0:
                histories = outcomes(paired)
            effects.extend(
                (
                    statistics.fmean(paired),
                    statistics.stdev(paired) / len(paired) ** 0.5,
                )
            )
        return (
            len(self.deltas),
            n,
            *self.pairs,
            *histories,
            self.same * self.repeats / n,
            *map(statistics.fmean, zip(*self.source, strict=True)),
            *(x / n for x in self.totals),
            *effects,
        )


def report(rows, label, extra=(), *, cohort="source", same="identical_menu"):
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    columns = [
        cohort,
        "law",
        "cap",
        label,
        "vs",
        "histories",
        "pairs",
        "wins",
        "ties",
        "losses",
        "history_wins",
        "history_ties",
        "history_losses",
        same,
        "source_wins",
        "initial_rows",
        "recurrent_rows",
        *extra,
    ]
    fields = (*SCORES, *COSTS)
    columns.extend([*fields, *("ref_" + x for x in fields)])
    for x in SCORES:
        columns.extend(("delta_" + x, "se_" + x))
    out.writerow(columns)
    for key, stats in sorted(rows.items()):
        line = [
            *key,
            *(f"{x:.9f}" if isinstance(x, float) else x for x in stats.summary()),
        ]
        require(len(line) == len(columns), "column count")
        out.writerow(line)
