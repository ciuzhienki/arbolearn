"""Separate finite-menu accuracy, coupled actions, step safety, and performance."""

import csv
import math
import statistics
from collections import defaultdict

from account import tsv
from scope import (
    BLOCKS,
    CENTERS,
    GAINS,
    HISTORY,
    LEGACY,
    PANELS,
    POLICIES,
    TASKS,
    check,
)

FAMILY = 32
COMMON = (
    ("mse", "Stages2", "Joint8", 1.0),
    ("mse", "Stages2", "Joint4", 1.0),
    ("mse", "Stages2", "Joint2", 1.0),
    ("read", "Stages2", "Joint8", 0.75),
    ("read", "Stages2", "Joint4", 1.0),
    ("product", "Stages2", "Joint2", 1.0),
)
LIVE = (
    ("service", "LiveStages", "LiveJoint8", 1.0),
    ("product", "LiveStages", "LiveJoint2", 1.0),
    ("service", "Record", "Full", 0.95),
    ("service", "Coupled", "Record", 1.1),
)


def adjusted(wins):
    return min(
        1.0,
        FAMILY
        * sum(math.comb(BLOCKS, n) for n in range(wins, BLOCKS + 1))
        / (1 << BLOCKS),
    )


def contrast(xs, ys, limit):
    check(
        len(xs) == len(ys) == BLOCKS and min(ys) > 0 and min(xs) >= 0, "bad ratio data"
    )
    ratios = [x / y for x, y in zip(xs, ys, strict=True)]
    ranks = sorted(ratios)
    wins = sum(x < limit for x in ratios)
    p = adjusted(wins)
    return (
        wins,
        p,
        int(p <= 0.05),
        statistics.median(ratios),
        ranks[4],
        ranks[19],
        sum(xs) / sum(ys),
        max(ratios),
        ratios.index(max(ratios)),
    )


def rate(job, method):
    return statistics.mean(job.clocks[method]) / job.calls


def compare(jobs, keys, metric, num, den, limit):
    def value(j, name):
        if metric in ("read", "service"):
            return rate(j, name)
        short = "Stages2" if name == "LiveStages" else name.removeprefix("Live")
        loss = j.mse(keys.get(short, short))
        return loss * rate(j, name) if metric == "product" else loss

    return (
        metric,
        num,
        den,
        limit,
        *contrast([value(j, num) for j in jobs], [value(j, den) for j in jobs], limit),
    )


def timing(jobs):
    for name in sorted(jobs[0].clocks):
        cost = [rate(j, name) for j in jobs]
        ratios = [max(j.clocks[name]) / min(j.clocks[name]) for j in jobs]
        yield (
            name,
            statistics.mean(cost),
            statistics.median(cost),
            max(cost),
            statistics.median(ratios),
            max(ratios),
            ratios.index(max(ratios)),
        )


def gains(jobs, keys):
    truth = [t for j in jobs for t in j.truth]
    n = len(truth)
    for label in GAINS:
        estimates = [v for j in jobs for v in j.gains[label]]
        errors = [v - t for v, t in zip(estimates, truth, strict=True)]
        peak = max(range(n), key=lambda k: abs(errors[k]))
        block, slot = divmod(peak, jobs[0].calls)
        mse = sum(e * e for e in errors) / n
        yield (
            label,
            int(label in keys.values()),
            statistics.mean(estimates),
            statistics.mean(errors),
            mse,
            sum(x < -1e-12 for x in estimates),
            sum(abs(x) < 1e-12 for x in estimates),
            errors[peak],
            truth[peak],
            estimates[peak],
            block,
            slot,
        )


def combine(items):
    count = sum(s.n for s in items)
    index = min(range(len(items)), key=lambda b: items[b].worst)
    case = min(range(len(items)), key=lambda b: items[b].tail)
    return (
        count,
        sum(s.error for s in items) / count,
        sum(s.gain for s in items) / count,
        sum(s.regressions for s in items),
        sum(s.wrong for s in items),
        items[index].worst,
        index,
        items[index].index,
        sum(s.score for s in items) / count,
        sum(s.drops for s in items),
        items[case].tail,
        case,
        items[case].case,
        sum(s.regret for s in items) / count,
        sum(s.hit for s in items) / count,
        sum(s.negative for s in items),
        max(s.risk for s in items),
    )


def history(old):
    with (LEGACY / "tables/steps.tsv").open() as f:
        previous = {
            (r["panel"], r["target"] + r["step"]): r
            for r in csv.DictReader(f, delimiter="\t")
            if r["task"] == "boards"
        }
    for panel in PANELS[1:]:
        for label in HISTORY:
            value = combine([old[panel, b][label] for b in range(BLOCKS)])
            row = previous[panel, label]
            check(
                abs(value[2] - float(row["mean_gain"])) < 1e-12
                and value[3] == int(row["regressions"])
                and abs(value[5] - float(row["min_gain"])) < 1e-12
                and value[6] == int(row["block"]),
                f"historical diagnosis changed for {label} {panel}",
            )
            yield (
                panel,
                label,
                value[0],
                value[2],
                value[3],
                value[4],
                value[3] - value[4],
                *value[5:8],
            )


def charges(jobs):
    n = sum(j.calls for j in jobs)
    total = sum(j.slots for j in jobs)
    moves = [sum(v) for v in zip(*(j.moves for j in jobs), strict=True)]
    return (
        n,
        total,
        sum(j.paid for j in jobs),
        sum(j.expected for j in jobs) / n,
        sum(j.floor for j in jobs) / n,
        sum(j.truth[k] for j in jobs for k in range(j.calls)) / n,
        sum(j.certified for j in jobs),
        sum(j.guarantee for j in jobs) / n,
        *moves,
    )


HEADERS = {
    "gains": "method selected estimate bias mse negatives near_zero worst_error truth observed block packet",
    "time": "method mean_ns median_ns peak_ns median_spread max_spread block",
    "policy": "method calls label_mse ce_gain regressions nonpositive_slope worst_ce block packet score_gain declines worst_score score_block score_packet regret best_mass negative max_debt",
    "work": "requests slots paid expected_per_call increment_floor oracle_gain certified average_certificate raw_down raw_up raw_switch move_down move_up move_switch",
    "tests": "metric numerator denominator limit wins adjusted_p pass median lower upper pooled worst block",
}


def tables(jobs, centers, old):
    rows = defaultdict(list)
    for panel in PANELS:
        for task in TASKS:
            batch = sorted(
                (j for j in jobs if j.panel == panel and j.task == task),
                key=lambda j: j.block,
            )
            check(
                [j.block for j in batch]
                == list(range(1 if panel == "validation" else BLOCKS)),
                "block index",
            )
            selected = {
                f"Joint{n}": f"{c}{n}"
                for n, v in zip((2, 4, 8), centers[task], strict=True)
                for c, val in CENTERS.items()
                if val == v
            }
            check(len(selected) == 3, "missing selected control")
            for name, items in [
                ("gains", gains(batch, selected)),
                ("time", timing(batch)),
            ]:
                rows[name].extend((panel, task, *r) for r in items)
            rows["work"].append((panel, task, *charges(batch)))
            for name in POLICIES:
                rows["policy"].append(
                    (panel, task, name, *combine([j.policies[name] for j in batch]))
                )
            if panel != "validation":
                for pair in COMMON + (LIVE if task == "stations" else ()):
                    rows["tests"].append(
                        (panel, task, *compare(batch, selected, *pair))
                    )
    check(len(rows["tests"]) == FAMILY, "comparison family changed")
    data = {
        name + ".tsv": tsv("panel task " + columns, rows[name])
        for name, columns in HEADERS.items()
    }
    data["history.tsv"] = tsv(
        "panel method n mean_gain regressions nonpositive_slope overshoot worst block packet",
        history(old),
    )
    return data
