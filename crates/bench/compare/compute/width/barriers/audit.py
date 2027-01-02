"""Read the registered panels and independently check the two rank schedules."""

import math
import sys
from collections import Counter
from fractions import Fraction
from functools import cache
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prediction"))
try:
    from replay import clocks, design, report, review
finally:
    sys.path.pop(0)


@cache
def counts(m, budget, mode):
    """Return sorted root visit counts by accounting for each eliminated action."""
    design.require(mode in ("W", "M") and 1 <= m <= min(budget, 16), "schedule")
    if m == 1:
        return (budget,)
    weights = [
        Fraction(s, (s - 1) ** 2) if mode == "W" else Fraction(1, s)
        for s in range(2, m + 1)
    ]
    total = sum(weights) + weights[0]
    q = [1 + int((budget - m) * w / total) for w in weights]
    spare = budget - sum(q) - q[0]
    design.require(0 <= spare < m, "unspent visits")
    return q[0] + (spare + 1) // 2, q[0] + spare // 2, *q[1:]


def allocations(groups):
    rows = Counter()
    for task, group in groups.items():
        for unit in group:
            for (p, r, b, m), play in unit.plays.items():
                if m[0] in "WM":
                    k = min(len(unit.labels), int(m[1:]))
                    schedule = counts(k, b, m[0])
                    design.require(
                        play.admitted == unit.plays[p, r, b, "T" + m[1:]].admitted
                        and play.tried == play.admitted
                        and play.visits == b
                        and play.peak == schedule[0],
                        "coverage, cost or peak",
                    )
                    rows[task, m, k, b, schedule] += 1
    for (task, method, k, b, expected), n in sorted(rows.items()):
        yield task, method, k, b, n, expected[0], ",".join(map(str, expected))


def pooled_se(parts):
    return math.hypot(*(p.se for p in parts)) / len(parts)


def rescale(group, name, part, h):
    loss = fmean(u.loss(c, "T16") for u in group for c in design.CASES)
    value = part.gain * h / loss if loss else "-"
    return name, loss / design.SCALE[group[0].unit.task], part.gain, part.se, value


class Report(report.Report):
    def __init__(self):
        super().__init__()
        self.tables.update(
            schedule=report.sheet(
                "stage task method candidates visits decisions verified_peak planned_counts"
            ),
            clocks=report.sheet(
                "stage task method pairs ratio median_pair_ratio over_5ms excess_ns_in_slow_pairs other_ratio"
            ),
            sensitivity=report.sheet(
                "stage task contrast evaluation_H gain se evaluation_gain"
            ),
            diagnostic=report.sheet(
                "stage method gain se_by_block independent_se tuned strong low high rows_ratio moves_ratio time_ratio shared quality efficiency"
            ),
        )

    def inspect(self, stage, groups):
        super().inspect(stage, groups)
        self.tables["schedule"].extend((stage, *row) for row in allocations(groups))
        for task, group in groups.items():
            for m in ("W16", "M16"):
                self.tables["clocks"].append((stage, task, *clocks(group, m)))

    def score(self, stage, groups):
        super().score(stage, groups)
        for method in ("W", "M"):
            parts, tuned, fixed, at = [], [], [], {b: [] for b in design.BUDGETS}
            for task, group in groups.items():
                picks, h = self.choices[task]
                contrast = method + "16"
                main = report.paired(group, contrast, "T16", 0, h)[0]
                self.tables["sensitivity"].append(
                    (stage, task, *rescale(group, contrast, main, h))
                )
                parts.append(main)
                tuned.append(report.paired(group, picks[method], picks["T"], 0, h)[0])
                fixed.append(
                    report.paired(group, picks[method], picks["fixed"], 0, h)[0]
                )
                for b in design.BUDGETS:
                    at[b].append(report.paired(group, contrast, "T16", b, h)[0])
                if method == "W":
                    relative = report.paired(group, "W16", "M16", 0, h)[0]
                    self.tables["sensitivity"].append(
                        (stage, task, *rescale(group, "W16-M16", relative, h))
                    )
            pooled = report.combine(parts)
            widths = report.combine(tuned)
            budgets = [report.combine(at[b]) for b in design.BUDGETS]
            flags = report.checks(parts, widths, budgets)
            if method == "W" and stage == "screen":
                design.require(tuple(flags[1:]) == self.routes, "primary decision")
            self.tables["diagnostic"].append(
                (
                    stage,
                    method,
                    pooled.gain,
                    pooled.se,
                    pooled_se(parts),
                    widths.gain,
                    report.combine(fixed).gain,
                    *(x.gain for x in budgets),
                    pooled.rows,
                    pooled.moves,
                    pooled.time,
                    *map(int, flags),
                )
            )


def configure():
    design.HERE = review.HERE = HERE
    review.Report = Report


if __name__ == "__main__":
    configure()
    review.main()
