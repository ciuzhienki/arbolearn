"""Frozen paired tests and descriptive deployment controls."""

import math
import statistics as st
import sys
from functools import cache
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit
import intervals
from experiment import BLIND, CONTROLS, TOLERANCE
from records import BUDGETS, FIXED, TASKS, require
from screen import qualifies
from tables import LIMIT, table

TESTS = 30
TAIL = 0.05 / (2 * TESTS)
N = sum(BLIND.values())
PAIRS = N // 2
WORST = math.ceil(0.05 * N)


def trim(x):
    return x if abs(x) > TOLERANCE else 0.0


@cache
def upper(count):
    require(0 <= count <= PAIRS, "wrong risk count")
    if count == PAIRS:
        return 1.0
    factors = [math.comb(PAIRS, i) for i in range(count + 1)]

    def cdf(p):
        return math.fsum(
            c * p**i * (1 - p) ** (PAIRS - i) for i, c in enumerate(factors)
        )

    return intervals.inverse(cdf, 2 * TAIL, 1.0)


def risk(deltas, starts, threshold):
    require(len(deltas) == len(starts) == N, "wrong panel size")
    live = [d < -threshold for d in deltas]
    reset = [d < -threshold for d in starts]
    events = [x or y for x, y in zip(live, reset, strict=True)]
    count = sum(a or b for a, b in zip(events[::2], events[1::2], strict=True))
    return {
        "live_severe": sum(live),
        "reset_severe": sum(reset),
        "severe": sum(events),
        "severe_pairs": count,
        "upper_risk": upper(count),
    }


def inference(deltas, starts, threshold, bounds, exchanged):
    safety = risk(deltas, starts, threshold)
    pairs = intervals.clusters(deltas)
    split = BLIND["a"] // 2
    a, b = st.fmean(pairs[:split]), st.fmean(pairs[split:])
    center = st.fmean(pairs)
    se = st.stdev(pairs) / math.sqrt(PAIRS)
    half = intervals.critical(PAIRS, TAIL) * se
    low, high = center - half, center + half
    gain = se > 0 and min(a, b, low, bounds[0]) > 0
    harm = se > 0 and max(a, b, high, bounds[1]) < 0
    worst = deltas.index(min(deltas))
    offset = worst if worst < BLIND["a"] else worst - BLIND["a"]
    wins, tied, lost, minimum = intervals.counts(deltas)
    return {
        "delta_a": a,
        "delta_b": b,
        "delta": center,
        "se": se,
        "lower": low,
        "upper": high,
        "bootstrap_low": bounds[0],
        "bootstrap_high": bounds[1],
        "wins": wins,
        "ties": tied,
        "losses": lost,
        "worst": minimum,
        "panel": "a" if worst < BLIND["a"] else "b",
        "offset": offset + 1,
        "worst5": st.fmean(sorted(deltas)[:WORST]),
        "start_delta": st.fmean(starts),
        "start_losses": sum(x < 0 for x in starts),
        "start_worst": min(starts),
        **safety,
        "nonzero_pairs": sum(x != 0 for x in pairs),
        "fit_se": "na" if exchanged else st.stdev(deltas) / math.sqrt(N),
        "gain": int(gain),
        "harm": int(harm),
        "passes": int(gain and safety["upper_risk"] < 0.05),
    }


def assign(groups, thresholds):
    for key, runs in groups.items():
        require(len(runs) == N, "missing blind fits")
        for a, b in zip(runs[::2], runs[1::2], strict=True):
            a.names["exchange"] = b.names["choice"]
            b.names["exchange"] = a.names["choice"]
        for run in runs:
            run.names["matched"] = run.names[
                "pooled" if run.advantage > thresholds[key] else "fixed"
            ]


def policies(runs, method):
    return [r.outcomes[r.names[method]] for r in runs]


def differences(left, right):
    return [trim(a - b) for a, b in zip(left, right, strict=True)]


def gates(results):
    require(len(results) == TESTS, "missing comparisons")
    good = set()
    all_safe = True
    totals = [0] * 7
    rows = []
    for task, end in product(TASKS, BUDGETS):
        scores = {label: results[task, end, label] for label in CONTROLS}
        personal = bool(
            scores["fixed"]["passes"]
            and scores["exchange"]["passes"]
            and not scores["uniform"]["harm"]
            and not scores["ema_swa"]["harm"]
        )
        if personal:
            good.add((task, end))
        safe = scores["fixed"]["upper_risk"] < 0.05 and not scores["fixed"]["harm"]
        all_safe = all_safe and safe
        counts = [
            sum(row["gain"] for row in scores.values()),
            sum(row["harm"] for row in scores.values()),
            sum(row["upper_risk"] < 0.05 for row in scores.values()),
            sum(row["passes"] for row in scores.values()),
            int(personal),
            int(personal and scores["pooled"]["passes"]),
            int(safe),
        ]
        rows.append((task, end, *counts, "na"))
        totals = [i + j for i, j in zip(totals, counts, strict=True)]
    rows.append(("all", "both", *totals, int(qualifies(good) and all_safe)))
    return table(
        "task end gains harms risk_clear passes per_fit split fixed_clear broader", rows
    )


def primary(groups):
    contrasts = {}
    for task, end, label in product(TASKS, BUDGETS, CONTROLS):
        runs = groups[task, end]
        selected = policies(runs, "choice")
        control = policies(runs, label)
        delta = differences([v.mean for v in selected], [v.mean for v in control])
        starts = differences([v.start for v in selected], [v.start for v in control])
        contrast = (task, end, label)
        contrasts[contrast] = (selected, control, delta, starts)
    vectors = {k: tuple(intervals.clusters(v[2])) for k, v in contrasts.items()}
    limits = intervals.bootstrap({v: v for v in vectors.values()}, alpha=TAIL)
    stats = {}
    rows = []
    for key, (left, right, delta, starts) in contrasts.items():
        task, end, label = key
        stats[key] = inference(
            delta, starts, LIMIT[task], limits[vectors[key]], label == "exchange"
        )
        reference = (
            groups[task, end][0].names[label]
            if label in ("fixed", "ema_swa", "uniform")
            else "varies"
        )
        rows.append(
            (
                *key,
                reference,
                N,
                PAIRS,
                st.fmean(v.mean for v in left),
                st.fmean(v.mean for v in right),
                *stats[key].values(),
            )
        )
    header = "task end control reference fits pairs mean baseline " + " ".join(
        next(iter(stats.values()))
    )
    return table(header, rows), gates(stats)


def tabular(run):
    _, states, truth = audit.oracle(run.task)
    regret = [
        max(truth[s]) - truth[s][action]
        for s, action in zip(states, run.planned, strict=True)
    ]
    return audit.Outcome(
        *audit.returns(run.task, run.planned),
        st.fmean(regret),
        None,
        st.fmean(float(g <= 1e-10) for g in regret),
        None,
        run.planned,
    )


def matrix(groups):
    rows = []
    for task, end in product(TASKS, BUDGETS):
        runs = groups[task, end]
        anchor = policies(runs, "fixed")
        selected = policies(runs, "choice")
        for tag in ("choice", *CONTROLS, "matched", "tabular", *FIXED[1:]):
            if tag == "tabular":
                outcomes = list(map(tabular, runs))
                changed = "na"
            elif tag in FIXED[1:]:
                outcomes = [r.outcomes[tag] for r in runs]
                changed = sum(r.names["fixed"] != tag for r in runs)
            else:
                outcomes = policies(runs, tag)
                changed = sum(r.names[tag] != r.names["fixed"] for r in runs)
            actions = sum(
                a.actions != b.actions for a, b in zip(outcomes, anchor, strict=True)
            )
            means = [
                st.fmean(getattr(v, name) for v in outcomes)
                if getattr(outcomes[0], name) is not None
                else "na"
                for name in audit.Outcome._fields[:-1]
            ]
            gains = differences([v.mean for v in selected], [v.mean for v in outcomes])
            reset = differences(
                [v.start for v in selected], [v.start for v in outcomes]
            )
            losses = risk(gains, reset, LIMIT[task])
            rows.append(
                (
                    task,
                    end,
                    tag,
                    N,
                    *means,
                    changed,
                    actions,
                    st.fmean(gains),
                    *intervals.counts(gains),
                    losses["severe"],
                    losses["severe_pairs"],
                )
            )
    return table(
        "task end method fits mean start regret concordance optimal gap_mae switches changed_policies "
        "choice_delta wins ties losses worst severe severe_pairs",
        rows,
    )


def frequencies(groups):
    rows = []
    for (task, end), runs in sorted(groups.items()):
        for tag in ("choice", "pooled", "matched", "exchange"):
            picks = [run.names[tag] for run in runs]
            rows.append((task, end, tag, *(picks.count(name) for name in FIXED)))
    return table("task end method " + " ".join(FIXED), rows)
