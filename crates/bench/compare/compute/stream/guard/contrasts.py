"""Paired comparisons, tail constraints, and descriptive diagnostics for the fallback."""

import math
import statistics as st
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit
import intervals
from design import CONTROL, MEANS, PANELS, TOLERANCE
from records import BUDGETS, TASKS, checkpoints, require, scope
from tables import LIMIT, table

TESTS = 30
TAIL = 0.05 / (2 * TESTS)
N = PANELS["a"] + PANELS["b"]
CLUSTERS = N // 2
LOWEST = math.ceil(N * 0.05)


def clipped(x):
    return x if abs(x) > TOLERANCE else 0.0


def upper(k):
    """Invert the exact cluster event tail at the one-sided family threshold."""
    require(0 <= k <= CLUSTERS, "severe cluster count")
    if k == CLUSTERS:
        return 1.0
    terms = [math.comb(CLUSTERS, i) for i in range(k + 1)]

    def probability(p):
        return math.fsum(
            c * p**j * (1 - p) ** (CLUSTERS - j) for j, c in enumerate(terms)
        )

    return intervals.inverse(probability, 2 * TAIL, 1.0)


def infer(deltas, limit, bounds):
    require(len(deltas) == N, "incomplete blind panel")
    paired = intervals.clusters(deltas)
    m = PANELS["a"] // 2
    a, b = st.fmean(paired[:m]), st.fmean(paired[m:])
    center = st.fmean(paired)
    se = st.stdev(paired) / math.sqrt(CLUSTERS)
    half = intervals.critical(CLUSTERS, TAIL) * se
    lo, hi = center - half, center + half
    positive = se > 0 and min(a, b, lo, bounds[0]) > 0
    negative = se > 0 and max(a, b, hi, bounds[1]) < 0
    events = [d < -limit for d in deltas]
    count = sum(x or y for x, y in zip(events[::2], events[1::2], strict=True))
    risk = upper(count)
    return {
        "delta_a": a,
        "delta_b": b,
        "delta": center,
        "se": se,
        "lower": lo,
        "upper": hi,
        "bootstrap_low": bounds[0],
        "bootstrap_high": bounds[1],
        "worst5": st.fmean(sorted(deltas)[:LOWEST]),
        "severe": sum(events),
        "pairs_severe": count,
        "upper_risk": risk,
        "gain": int(positive),
        "harm": int(negative),
        "passes": int(positive and risk < 0.05),
    }


def groups(by_task, picks):
    for task, end in product(TASKS, BUDGETS):
        key = scope(task, "huber", end)
        rows = by_task[key]
        require(len(rows) == N, "missing blind observations")
        for label in CONTROL:
            reference = picks[key].get(label, label)
            yield (task, end, label, reference), rows


def delta(rows, reference, metric="mean"):
    return [
        clipped(
            getattr(r.outcomes["guard"], metric)
            - getattr(r.outcomes[reference], metric)
        )
        for r in rows
    ]


def gate(outcomes):
    require(len(outcomes) == TESTS, "incomplete family")
    rows = []
    for label in (*CONTROL, "all"):
        scores = [v for k, v in outcomes.items() if k[2] == label or label == "all"]
        n = len(scores)
        require(n == (TESTS if label == "all" else 6), "missing control")
        wins = sum(x["gain"] for x in scores)
        losses = sum(x["harm"] for x in scores)
        safe = sum(x["upper_risk"] < 0.05 for x in scores)
        passed = sum(x["passes"] for x in scores)
        rows.append(
            (label, n, wins, losses, n - wins - losses, safe, passed, int(passed == n))
        )
    return table(
        "control comparisons gains harms inconclusive risk_below_limit passes all_pass",
        rows,
    )


def comparisons(by_task, picks):
    deltas = {k: delta(r, k[-1]) for k, r in groups(by_task, picks)}
    clusters = {k: tuple(intervals.clusters(d)) for k, d in deltas.items()}
    # Identical controls share the same empirical distribution but retain their places in the correction.
    bootstrap = intervals.bootstrap({v: v for v in clusters.values()}, alpha=TAIL)
    rows, results = [], {}
    for key, runs in groups(by_task, picks):
        task, end, label, ref = key
        scores = deltas[key]
        limits = infer(scores, LIMIT[task], bootstrap[clusters[key]])
        results[key] = limits
        start = delta(runs, ref, "start")
        worst = scores.index(min(scores))
        group = "a" if worst < PANELS["a"] else "b"
        selection = 192 * TASKS[task] * end if label in ("fixed", "ema_swa") else 0
        rows.append(
            (
                *key,
                N,
                CLUSTERS,
                st.fmean(r.outcomes["guard"].mean for r in runs),
                st.fmean(r.outcomes[ref].mean for r in runs),
                *limits.values(),
                *intervals.counts(scores),
                group,
                worst % PANELS["a"] + 1,
                st.fmean(start),
                sum(x < 0 for x in start),
                min(start),
                sum(x < -LIMIT[task] for x in start),
                selection,
            )
        )
    fields = " ".join(next(iter(results.values())))
    return table(
        f"task end control reference seeds pairs mean baseline {fields} "
        "wins ties losses worst panel offset start_delta start_losses start_worst "
        "start_severe selection_rows",
        rows,
    ), gate(results)


def strata(by_task, picks):
    out = []
    for key, runs in groups(by_task, picks):
        for fallback in (True, False):
            subset = [r for r in runs if (r.retained == 1) == fallback]
            if not subset:
                continue
            values = delta(subset, key[-1])
            out.append(
                (
                    *key,
                    int(fallback),
                    len(values),
                    sum(r.partner == 1 for r in subset),
                    st.fmean(values),
                    *intervals.counts(values),
                    sum(x < -LIMIT[key[0]] for x in values),
                )
            )
    return table(
        "task end control reference fallback seeds partner_fallback delta wins ties "
        "losses worst severe",
        out,
    )


def cost(run, method):
    p, end, batch = run.parameters, run.end, TASKS[run.task]
    own = method in ("guard", "stable")
    peer = method in ("exchange", "exchange_stable")
    steps = int(method) if method.isdecimal() else end
    params = 0 if method.isdecimal() else 8 * p
    if method in ("guard", "exchange"):
        params *= 2
    probe = (
        audit.checkpoint_bytes(run.task, "stable") - 68 - 8 * p if own or peer else 0
    )
    return (
        batch * end,
        len(checkpoints(end)),
        batch * steps,
        9 * own,
        batch * end * peer,
        9 * peer,
        params,
        probe,
        4 * p * (steps < end),
        4 * p,
    )


def matrix(by_task):
    rows = []
    for task, end in product(TASKS, BUDGETS):
        runs = by_task[scope(task, "huber", end)]
        labels = (*map(str, sorted(checkpoints(end))), *MEANS, "guard", "exchange")
        for label in labels:
            outcomes = [r.outcomes[label] for r in runs]
            means = [
                st.fmean(getattr(o, name) for o in outcomes)
                for name in audit.Outcome._fields[:-1]
            ]
            rows.append(
                (
                    task,
                    end,
                    label,
                    N,
                    *means,
                    st.fmean(r.tail for r in runs),
                    *cost(runs[0], label),
                )
            )
    return table(
        "task end method seeds mean start regret concordance optimal gap_mae huber_tail "
        "matched_rows matched_probes solo_rows solo_probes peer_rows peer_probes "
        "mean_bytes probe_bytes continuation_bytes inference_bytes",
        rows,
    )


def selection(plan, final):
    rows = []
    for task, end in product(TASKS, BUDGETS):
        key = scope(task, "huber", end)
        for label, choices in plan["picks"][key].items():
            first, second = choices
            rows.append(
                (
                    task,
                    end,
                    label,
                    first,
                    second,
                    plan["means"][key][first],
                    plan["means"][key][second],
                    final["means"][key][first],
                    final["means"][key][second],
                    final["picks"][key][label],
                )
            )
    return table(
        "task end control first second development_first development_second "
        "validation_first validation_second winner",
        rows,
    )
