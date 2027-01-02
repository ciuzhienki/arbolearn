"""Freeze window choices on logged outcomes and compare paired future streams."""

import math
import statistics as st
from collections import Counter, defaultdict
from functools import lru_cache

from model import BUDGETS, GRID, SCHEDULES, WINDOWS, require, share

ALLOCATIONS = ("equal", "old", "static", "history", "window", "decay")
METHODS = (*ALLOCATIONS, "adaptive", "greedy", "plan")
CONTROLS = (*ALLOCATIONS, "greedy", "plan")
PAIRS = tuple(("adaptive", k) for k in CONTROLS) + (("old", "equal"),)
Z = st.NormalDist().inv_cdf(1 - 0.025 / 180)
EPS = 1e-12


def row(*fields):
    return (
        "\t".join(f"{x:.9f}" if isinstance(x, float) else str(x) for x in fields) + "\n"
    )


def select(means):
    return next(i for i, v in enumerate(means) if max(means) - v <= EPS)


def tune(stage, samples):
    totals = defaultdict(list)
    for _, _, batches in samples:
        for b in batches:
            for n in BUDGETS:
                y = b.values(n, validation=True)
                for name, candidates in b.choices().items():
                    for j, portion in enumerate(candidates):
                        totals[n, name, j].append(y[portion])
    out = ""
    chosen = {}
    for n in BUDGETS:
        for name, params in GRID.items():
            values = [st.fmean(totals[n, name, j]) for j in range(5)]
            chosen[n, name] = select(values)
            for param, score in zip(params, values, strict=True):
                out += row(stage, n, name, param, score)
    return out, chosen


def choices(chosen):
    return row("budget", *GRID) + "".join(
        row(n, *(params[chosen[n, k]] for k, params in GRID.items())) for n in BUDGETS
    )


def profile(budget, schedule, batches, chosen):
    out = defaultdict(list)
    for prior, b in zip(SCHEDULES[schedule], batches, strict=True):
        parts = {
            name: values[chosen[budget, name]] for name, values in b.choices().items()
        }
        parts.update(equal=4, old=6, history=b.forecast[-1])
        y = b.values(budget)
        for name, k in parts.items():
            out[name].append(y[k])
            out[name + "_share"].append(k / 8)
        for name in ("greedy", "plan"):
            out[name].append(y[name])
        out["memory"].append(WINDOWS[b.forecast[15 + chosen[budget, "adaptive"]]])
        out["informed"].append(y[share(prior / 100)])
        out["best"].append(max(y[k] for k in range(2, 7)))
    return out


@lru_cache
def upper(k):
    require(0 <= k <= 384, "risk count")
    if k == 384:
        return 1.0
    l, r = 0.0, 1.0
    for _ in range(54):
        p = (l + r) / 2
        tail = math.fsum(
            math.comb(384, j) * p**j * (1 - p) ** (384 - j) for j in range(k + 1)
        )
        if tail > 0.025 / 180:
            l = p
        else:
            r = p
    return r


def assess(key, streams):
    require(
        len(streams) == 768 and all(len(d) == 8 for d in streams), "paired dimensions"
    )
    delta = list(map(st.fmean, streams))
    groups = [delta[::2], delta[1::2]]
    a, b = st.fmean(delta[:384]), st.fmean(delta[384:])
    mean = st.fmean(delta)
    se = math.sqrt(sum(st.variance(g) for g in groups) / 1536)
    lo, hi = mean - Z * se, mean + Z * se
    direction = int(se > 0 and min(a, b, lo) > 0) - int(se > 0 and max(a, b, hi) < 0)
    wins = sum(t > EPS for t in delta)
    losses = sum(t < -EPS for t in delta)
    tie = all(t == 0 for t in delta)
    stable = min(a, b, lo) > -1 / 256 and (se > 0 or tie)
    periods = list(map(st.fmean, zip(*streams, strict=True)))
    report = row(
        *key,
        mean,
        lo,
        hi,
        se,
        a,
        b,
        *(st.fmean(g) for g in groups),
        wins,
        768 - wins - losses,
        losses,
        min(delta),
        periods[0],
        st.fmean(periods[1:]),
        periods.index(min(periods)) + 1,
        min(periods),
        min(map(min, streams)),
        direction,
    )
    severe = [sum(min(d) < -1 / 32 - EPS for d in streams[i::2]) for i in range(2)]
    bounds = list(map(upper, severe))
    safe = max(bounds) < 0.05
    risk = row(*key, *severe, *bounds, int(safe))
    return report, risk, (direction == 1, stable, safe)


def gates(flags):
    require(len(flags) == 90, "comparison family")
    allocation = []
    risk = []
    transfer = []
    stable = []
    cost = []
    for (law, _, arm, reference), (gain, ok, safe) in flags.items():
        if arm != "adaptive":
            continue
        if reference not in ALLOCATIONS:
            cost.append(gain and safe)
            continue
        risk.append(safe)
        if law == "stable":
            stable.append(ok)
        elif law in ("sudden", "gradual"):
            allocation.append(gain)
        else:
            transfer.append(gain)
    tests = (allocation, transfer, stable, risk, cost)
    require(tuple(map(len, tests)) == (24, 24, 12, 60, 20), "decision family")
    return row("criterion", "passed", "required", "all") + "".join(
        row(name, sum(values), len(values), int(all(values)))
        for name, values in zip(
            ("drift", "transfer", "stable", "risk", "search"), tests, strict=True
        )
    )


def compare(trials):
    header = ("schedule", "budget", "method", "reference")
    paired = row(
        *header,
        "delta",
        "lower",
        "upper",
        "se",
        "a",
        "b",
        "bias75",
        "bias25",
        "wins",
        "ties",
        "losses",
        "worst_stream",
        "first",
        "later",
        "worst_period",
        "period_mean",
        "worst_batch",
        "direction",
    )
    risks = row(*header, "severe75", "severe25", "upper75", "upper25", "safe")
    totals = row("schedule", "budget", *METHODS, "informed", "best")
    tracking = row(
        "schedule",
        "budget",
        "batch",
        "actual",
        *ALLOCATIONS,
        "adaptive",
        *(f"w{n}" for n in WINDOWS),
    )
    flags = {}
    for schedule in SCHEDULES:
        for n in BUDGETS:
            samples = trials[schedule, n]
            totals += row(
                schedule,
                n,
                *(
                    st.fmean(y for s in samples for y in s[m])
                    for m in (*METHODS, "informed", "best")
                ),
            )
            for i, p in enumerate(SCHEDULES[schedule]):
                memory = Counter(s["memory"][i] for s in samples)
                tracking += row(
                    schedule,
                    n,
                    i + 1,
                    p / 100,
                    *(
                        st.fmean(s[k + "_share"][i] for s in samples)
                        for k in (*ALLOCATIONS, "adaptive")
                    ),
                    *(memory[k] for k in WINDOWS),
                )
            for m, r in PAIRS:
                key = schedule, n, m, r
                d = [[x - y for x, y in zip(s[m], s[r], strict=True)] for s in samples]
                mean, risk, flags[key] = assess(key, d)
                paired += mean
                risks += risk
    return {
        "summary.tsv": totals,
        "tracking.tsv": tracking,
        "contrasts.tsv": paired,
        "risks.tsv": risks,
        "decisions.tsv": gates(flags),
    }


def costs(runs):
    table = row(
        "panel",
        "streams",
        "games",
        "logging_steps",
        "calibration_games",
        "model_fits",
        "forecasts",
        "squared_errors",
        "root_sessions",
        "model_draws",
        "cue_draws",
        "sim_steps",
        "direct_scores",
        "continuations",
        "integrals",
    )
    for tag, _, n in runs:
        streams = n * (3 if tag in ("develop", "validate") else 5)
        batch = 8 * streams
        table += row(
            tag,
            streams,
            8 * batch,
            56 * batch,
            56 * streams,
            batch,
            11 * batch,
            280 * streams,
            170 * batch,
            1728 * batch,
            1536 * batch,
            4800 * batch,
            340 * batch,
            168 * batch,
            48 * batch,
        )
    detail = row(
        "method",
        "budget",
        "games",
        "fits",
        "calibration_games",
        "forecasts",
        "squared_errors",
        "discounter_updates",
        "draws",
        "sim_steps",
        "direct_scores",
        "continuations",
        "validation_candidates",
        "validation_streams",
    )
    for n in BUDGETS:
        for m in METHODS:
            search = m not in ("greedy", "plan")
            prob = (
                40
                if m == "adaptive"
                else 8
                if m in ("window", "decay", "history")
                else 0
            )
            choices = 5 if m in GRID else 0
            detail += row(
                m,
                n,
                64,
                8,
                56,
                prob,
                280 if m == "adaptive" else 0,
                56 if m == "decay" else 0,
                (1344 + n) * 8 if search else 0,
                (2112 + 7 * n) * 8 if search else 0,
                0 if search else 8 * 340,
                8 * 168 if m == "plan" else 0,
                choices,
                choices * 128 * 3,
            )
    return {"costs.tsv": table, "deployment.tsv": detail}
