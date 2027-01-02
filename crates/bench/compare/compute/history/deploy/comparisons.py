"""Pair deployments within each seed and separate changed-law return from the interaction."""

import math
import statistics as st
from functools import cache
from itertools import product
from typing import NamedTuple

from laws import LAWS, SHIFTS, shifts
from paired import ARMS, BUDGETS, CONTROLS, PROPOSALS, TASKS, recipes, require, table

# The support loader above adds the existing stream readers to sys.path.
# isort: split
import intervals
from tables import LIMIT

N = 512
TESTS = len(PROPOSALS) * len(CONTROLS) * len(TASKS) * len(BUDGETS) * len(SHIFTS)
TAIL = 0.05 / (2 * 3 * TESTS)
CRITICAL = intervals.critical(N, TAIL)


class Estimate(NamedTuple):
    a: float
    b: float
    mean: float
    se: float
    lower: float
    upper: float

    def positive(self):
        return self.se > 0 and min(self.a, self.b, self.lower) > 0


def estimate(v):
    require(
        len(v) == N and all(map(math.isfinite, v)), "missing or invalid differences"
    )
    avg = st.fmean(v)
    se = st.stdev(v) / math.sqrt(N)
    return Estimate(
        st.fmean(v[: N // 2]),
        st.fmean(v[N // 2 :]),
        avg,
        se,
        avg - CRITICAL * se,
        avg + CRITICAL * se,
    )


@cache
def risk_upper(k):
    require(0 <= k <= N, "invalid loss count")
    if k == N:
        return 1.0
    c = [math.comb(N, i) for i in range(k + 1)]

    def cdf(p):
        return math.fsum(a * p**i * (1 - p) ** (N - i) for i, a in enumerate(c))

    return intervals.inverse(cdf, 0.05 / TESTS, 1.0)


def worst(values):
    low = min(values)
    index = values.index(low)
    return low, ("a" if index < N // 2 else "b"), index % (N // 2) + 1


def differences(left, right, field="mean"):
    return [
        getattr(a, field) - getattr(b, field) for a, b in zip(left, right, strict=True)
    ]


def compare(old, new, resets, threshold):
    mean = estimate(new)
    reset = estimate(resets)
    interaction = estimate([x - y for x, y in zip(new, old, strict=True)])
    severe = sum(x < -threshold for x in new)
    upper = risk_upper(severe)
    guard = reset.lower > -threshold
    passed = mean.positive() and guard and upper < 0.05
    wins, ties, losses, _ = intervals.counts(new)
    return (
        st.fmean(old),
        *mean,
        *reset,
        *interaction,
        wins,
        ties,
        losses,
        *worst(new),
        *worst(resets),
        severe,
        upper,
        int(mean.positive()),
        int(guard),
        int(passed),
        int(passed and interaction.positive()),
    )


def report(groups):
    selected = recipes()
    metrics = []
    for task, end, arm in product(TASKS, BUDGETS, ARMS):
        for law in LAWS[task]:
            values = groups[task, end, law, arm]
            require(len(values) == N, "incomplete methods")
            scores = [
                None if col[0] is None else st.fmean(col)
                for col in zip(*values, strict=True)
            ]
            metrics.append((task, end, law, arm, selected[task, end][arm], N, *scores))
    tests = []
    for task, end, law, arm, control in product(
        TASKS, BUDGETS, SHIFTS, PROPOSALS, CONTROLS
    ):
        before = groups[task, end, "old", arm], groups[task, end, "old", control]
        after = groups[task, end, law, arm], groups[task, end, law, control]
        values = compare(
            differences(*before),
            differences(*after),
            differences(*after, "reset"),
            LIMIT[task],
        )
        tests.append((task, end, law, arm, control, *values))
    require(len(tests) == TESTS == 80, "incomplete tests")
    columns = " ".join(
        prefix + name
        for prefix in ("", "reset_", "interaction_")
        for name in Estimate._fields
    )
    summary = table(
        f"task horizon law arm control old_mean {columns} wins ties losses worst panel offset reset_worst reset_panel reset_offset severe risk_upper gain reset_ok passed specific",
        tests,
    )
    gates = []
    for arm, control in product(PROPOSALS, CONTROLS):
        selected_tests = [row for row in tests if row[3:5] == (arm, control)]
        require(len(selected_tests) == 8, "missing setting")
        gates.append(
            (
                arm,
                control,
                len(selected_tests),
                sum(row[-4] for row in selected_tests),
                sum(row[-3] for row in selected_tests),
                sum(row[-5] < 0.05 for row in selected_tests),
                sum(row[-2] for row in selected_tests),
                sum(row[-1] for row in selected_tests),
            )
        )
    return {
        "shifts.tsv": shifts(),
        "metrics.tsv": table(
            "task horizon law arm recipe fits mean reset regret optimal concordance gap_mae",
            metrics,
        ),
        "summary.tsv": summary,
        "gates.tsv": table(
            "arm control cells gain reset_ok risk_ok passed specific", gates
        ),
    }
