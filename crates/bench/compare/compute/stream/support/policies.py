"""Tie each exchanged model index to its recipient and evaluate the deployed action mask."""

import statistics as st
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import NamedTuple

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))

import audit
import contrasts as c
from cohort import BLIND, BUDGETS, FIXED, TASKS, TOL, choices, read, require
from evidence import inspect
from tables import LIMIT, table


class Policy(NamedTuple):
    mean: float
    start: float
    regret: float
    hits: float
    concordance: float | None
    gap_mae: float | None
    masked: int | None
    unsupported: int
    single: int
    actions: bytes


@dataclass
class Sample:
    outcomes: dict
    picks: dict
    eligible: set
    estimates: dict
    coverage: tuple
    anchor: str


def truth(fit):
    _, live, values = audit.oracle(fit.task)
    return [values[s] for s in live]


def policy(fit, model, minimum):
    values = truth(fit)
    if model == "modal":
        deployed = bytes(
            max(menu, key=row.__getitem__)
            for menu, row in zip(fit.menus, fit.counts, strict=True)
        )
    else:
        deployed = fit.policy(model, minimum)
    losses = [max(row) - row[a] for row, a in zip(values, deployed, strict=True)]
    visits = [row[a] for row, a in zip(fit.counts, deployed, strict=True)]
    if minimum:
        require(min(visits) >= minimum, "ineligible decision")
    ranking = gap = masked = None
    if model in fit.forecasts:
        full = fit.policy(model, 0)
        masked = sum(a != b for a, b in zip(full, deployed, strict=True))
        aligned = [
            (q, [row[a] for a in menu])
            for q, row, menu in zip(
                fit.forecasts[model], values, fit.menus, strict=True
            )
        ]
        diagnostics = audit.decisions(aligned)
        ranking, gap = diagnostics["concordance"], diagnostics["gap_mae"]
    return Policy(
        *audit.returns(fit.task, deployed),
        st.fmean(losses),
        st.fmean(x <= TOL for x in losses),
        ranking,
        gap,
        masked,
        visits.count(0),
        visits.count(1),
        deployed,
    )


def coverage(fit):
    slots = [n for row in fit.counts for n in row]
    unavailable = 0
    for values, row in zip(truth(fit), fit.counts, strict=True):
        best = max(values)
        if all(best - q > TOL or not n for q, n in zip(values, row, strict=True)):
            unavailable += 1
    return len(slots), slots.count(0), slots.count(1), len(fit.counts), unavailable


def snapshot(fit, picks):
    cache = {}

    def evaluate(name, m):
        if (name, m) not in cache:
            cache[name, m] = policy(fit, name, m)
        return cache[name, m]

    all_models = {name: evaluate(name, 1) for name in FIXED}
    grid, floor = picks["grid"].split("/")
    anchor = picks["fixed"]
    selected = {"pooled": fit.pooled, "repeated": fit.repeated}
    best = max(FIXED, key=lambda label: all_models[label].mean)
    all_models.update(
        fixed=all_models[anchor],
        grid=evaluate(grid, int(floor)),
        planner=evaluate("plan", picks["planner"]),
        plan1=evaluate("plan", 1),
        modal=evaluate("modal", 1),
        final=evaluate("read9", 1),
        raw_final=evaluate("read9", 0),
        raw_fixed=evaluate(anchor, 0),
        best8=all_models[best],
        pooled=all_models[fit.pooled],
        repeated=all_models[fit.repeated],
    )
    return Sample(all_models, selected, fit.eligible, fit.scores, coverage(fit), anchor)


def exchange(samples):
    for a, b in zip(samples[::2], samples[1::2], strict=True):
        for recipient, donor in ((a, b), (b, a)):
            for method in c.METHODS:
                index = donor.picks[method]
                recipient.picks["exchange_" + method] = index
                recipient.outcomes["exchange_" + method] = recipient.outcomes[index]
            peer = donor.picks["repeated"]
            safe = peer if peer in recipient.eligible else recipient.anchor
            recipient.outcomes["valid_exchange"] = recipient.outcomes[safe]


def samples(folder, bases, winners):
    groups = {key: [] for key in product(TASKS, BUDGETS)}
    anchors = choices(winners)
    for label, n in BLIND.items():
        panel = {key: [] for key in groups}
        for rows in read(folder, label, bases):
            for task, row, pair in zip(TASKS, rows, anchors, strict=True):
                for fit in inspect(task, row, pair):
                    key = task, fit.end
                    panel[key].append(snapshot(fit, winners[f"{task}.{fit.end}"]))
        for key, values in panel.items():
            require(len(values) == n, "wrong panel size")
            exchange(values)
            groups[key].extend(values)
        print(f"{label} verified {n * len(TASKS)} fits", file=sys.stderr, flush=True)
    return groups


def matrix(groups):
    rows = []
    for (task, end), fits in groups.items():
        for name in fits[0].outcomes:
            current = [f.outcomes[name] for f in fits]
            fixed = [f.outcomes["fixed"] for f in fits]
            means = [
                st.fmean(getattr(r, k) for r in current)
                if getattr(current[0], k) is not None
                else "na"
                for k in Policy._fields[:6]
            ]
            totals = [
                sum(getattr(r, k) for r in current)
                if getattr(current[0], k) is not None
                else "na"
                for k in Policy._fields[6:-1]
            ]
            gaps = [
                c.delta(r.mean, s.mean) for r, s in zip(current, fixed, strict=True)
            ]
            resets = [
                c.delta(r.start, s.start) for r, s in zip(current, fixed, strict=True)
            ]
            risks = c.risk(gaps, resets, LIMIT[task])
            changed = sum(
                r.actions != s.actions for r, s in zip(current, fixed, strict=True)
            )
            rows.append(
                (
                    task,
                    end,
                    name,
                    len(fits),
                    *means,
                    *totals,
                    changed,
                    st.fmean(gaps),
                    sum(x > 0 for x in gaps),
                    sum(x < 0 for x in gaps),
                    min(gaps),
                    sum(x < 0 for x in resets),
                    min(resets),
                    risks["severe"],
                )
            )
    return table(
        "task updates method fits mean reset regret hits rank gap_error mask_changes unsupported singleton different "
        "delta_fixed wins losses worst reset_losses reset_worst severe",
        rows,
    )


def diagnostics(groups):
    summaries = []
    switches = []
    for (task, end), fits in groups.items():
        totals = tuple(map(sum, zip(*(s.coverage for s in fits), strict=True)))
        eligible = sum(len(s.eligible) - 1 for s in fits)
        blocked = sum(s.picks["pooled"] not in s.eligible for s in fits)
        invalid = sum(s.picks["exchange_repeated"] not in s.eligible for s in fits)
        safe = [
            c.delta(s.outcomes["repeated"].mean, s.outcomes["valid_exchange"].mean)
            for s in fits
        ]
        summaries.append(
            (
                task,
                end,
                len(fits),
                *totals,
                eligible,
                eligible / (len(fits) * 7),
                blocked,
                invalid,
                st.fmean(safe),
                sum(x < 0 for x in safe),
            )
        )
        for method in c.METHODS:
            selected = [s.picks[method] for s in fits]
            switched = sum(s.picks[method] != s.anchor for s in fits)
            estimates = [s.estimates[s.picks[method]] for s in fits]
            errors = [
                v - s.outcomes[method].mean
                for v, s in zip(estimates, fits, strict=True)
            ]
            switches.append(
                (
                    task,
                    end,
                    method,
                    len(fits),
                    switched,
                    switched / len(fits),
                    st.fmean(estimates),
                    st.fmean(errors),
                    st.fmean(map(abs, errors)),
                    *(selected.count(name) for name in FIXED),
                )
            )
    return {
        "metrics.tsv": matrix(groups),
        "coverage.tsv": table(
            "task updates fits slots absent single states no_optimal eligible eligible_share blocked invalid_exchange "
            "repeated_delta_valid_exchange losses_valid_exchange",
            summaries,
        ),
        "choices.tsv": table(
            "task updates method fits switches fraction estimate bias mae "
            + " ".join(FIXED),
            switches,
        ),
    }
