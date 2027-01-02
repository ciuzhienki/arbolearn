"""Paired tests use one seed pair per setting, regardless of the number of states."""

import math
import statistics as st
from collections import Counter, defaultdict
from functools import cache
from itertools import product

from scores import SPLITS, metrics, planner, values
from targets import (
    BLIND,
    BUDGETS,
    EPS,
    FIXED,
    KEY,
    MASKS,
    NAMES,
    PANELS,
    TASKS,
    methods,
    oracle,
    require,
    text,
)

PRIMARY = ("RK", "RW", "RE", "YE", "EK")
EXTRA = ("YK", "RH", "EH", "RP", "EP", "YP", "KP")
N = sum(PANELS[x] for x in BLIND)
FAMILY = len(PRIMARY) * len(TASKS) * len(MASKS) * len(BUDGETS)
TAIL = 0.025 / (2 * FAMILY)
Z = st.NormalDist().inv_cdf(1 - TAIL)
SEVERE = 0.025
MARGIN = 0.0005
IDENT = (*KEY, "split")
SUMMARY = (
    *IDENT,
    "method",
    "fits",
    "return",
    "regret",
    "agreement",
    "hit",
    "near",
    "gap_error",
)
PAIR = (*IDENT, "first", "second")
WEIGHT_BYTES = 227 * 8


@cache
def upper(k, n=N):
    """Invert the lower binomial tail with the greatest term at k."""
    require(0 <= k <= n and n > 0, "invalid event count")
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(TAIL) / n)
    left = k / n
    right = 1.0
    logc = math.log(math.comb(n, k))
    for _ in range(55):
        p = (left + right) / 2
        if p >= 1:
            return 1.0
        total = term = 1.0
        for j in range(k, 0, -1):
            term *= j * (1 - p) / ((n - j + 1) * p)
            total += term
            if term < 1e-18:
                break
        if logc + k * math.log(p) + (n - k) * math.log1p(-p) + math.log(
            total
        ) > math.log(TAIL):
            left = p
        else:
            right = p
    return right


def verdict(lo, hi, a, b, forward, reverse):
    if lo == hi:
        return "constant"
    if lo > MARGIN and min(a, b) > 0:
        return "gain" if forward < 0.01 else "forward_risk"
    if hi < -MARGIN and max(a, b) < 0:
        return "loss" if reverse < 0.01 else "reverse_risk"
    if lo > -MARGIN and hi < MARGIN:
        return "parity" if max(forward, reverse) < 0.01 else "risk"
    return "open"


def difference(x, y):
    return 0.0 if abs(x - y) <= EPS else x - y


@cache
def median_indices(n):
    cumulative = 0
    for k in range(n):
        cumulative += math.comb(n, k)
        if cumulative / (1 << n) > TAIL:
            require(k > 0, "too few fits for a median interval")
            return k - 1, n - k
    raise ValueError("invalid sample size")


def compare(key, rows, pair):
    a, b = pair
    formal = key[-1] == "inside" and pair in PRIMARY
    ds = [difference(data[a].value, data[b].value) for data, _ in rows]
    require(len(ds) == N and all(map(math.isfinite, ds)), "paired rows")
    center = st.fmean(ds)
    halves = (st.fmean(ds[: N // 2]), st.fmean(ds[N // 2 :]))
    nloss = sum(x < -EPS for x in ds)
    nwin = sum(x > EPS for x in ds)
    neg = sum(x <= -SEVERE for x in ds)
    pos = sum(x >= SEVERE for x in ds)
    stats = (
        *key,
        a,
        b,
        N,
        center,
        *halves,
        st.median(ds),
        nwin,
        N - nwin - nloss,
        nloss,
        neg,
        pos,
    )
    if formal:
        radius = Z * st.stdev(ds) / math.sqrt(N)
        lo, hi = center - radius, center + radius
        risk, rev = upper(neg), upper(pos)
        ordered = sorted(ds)
        lower, upper_idx = median_indices(len(ds))
        stats += (
            lo,
            hi,
            ordered[lower],
            ordered[upper_idx],
            risk,
            rev,
            int(risk >= 0.01),
            int(rev >= 0.01),
            verdict(lo, hi, *halves, risk, rev),
        )
    worst = min(ds)
    i = ds.index(worst)
    panel, idx = divmod(i, N // 2)
    model = values(key[0], key[-1])
    one = rows[i][0]
    starts = [oracle.start_values(one[x].actions, model) for x in pair]
    harm, row = min((x - y, k) for k, (x, y) in enumerate(zip(*starts, strict=True)))
    case = (
        *key,
        a,
        b,
        BLIND[panel],
        idx,
        worst,
        row,
        harm,
        one[a].actions[row],
        one[b].actions[row],
        st.fmean(sorted(ds)[:103]),
    )
    return formal, stats, case


def results(entries, controls, blind, timing):
    expected = BLIND if blind else ("validation",)
    numbers = Counter()
    rows = defaultdict(list)
    for job, order, obs, pred, (_, clocks) in entries:
        require(
            job.panel in expected and job.index == numbers[job.panel, job.task],
            "job order",
        )
        numbers[job.panel, job.task] += 1
        for v, t in product(MASKS, BUDGETS):
            key = job.task, v, t
            arms = methods(controls, key)
            table = planner(v, order, obs[t], blind)
            for split, scores, uniform in metrics(*key, pred, table, arms, blind):
                rows[*key, split].append((scores, uniform))
            for name, (i, a) in arms.items():
                elapsed = clocks.get((v, t, i, a)) or clocks[v, t, i, 0]
                for component, ns in enumerate(elapsed):
                    timing[*key, name, component] += ns
    for panel in expected:
        for task in TASKS if blind else TASKS[:2]:
            require(numbers[panel, task] == PANELS[panel], "missing task fits")
    return rows


def means(key, rows):
    for name in rows[0][0]:
        yield (
            *key,
            name,
            len(rows),
            *(st.fmean(score[name][i] for score, _ in rows) for i in range(6)),
        )


def validate(entries, controls):
    matrix = [SUMMARY]
    groups = results(entries, controls, False, Counter())
    require(len(groups) == 8, "validation settings")
    for key, rows in groups.items():
        matrix.extend(means(key, rows))
    return text(matrix)


def recommendations(formal):
    verdicts = {tuple(row[:3]) + (row[4] + row[5],): row[-1] for row in formal}
    require(len(verdicts) == FAMILY, "registered comparisons")
    matrix = [
        ("candidate", "required_gains", "gains", "settings", "passed", "all_pass")
    ]
    for method, checks in (
        ("R", ("RK", "RW", "RE")),
        ("E", ("EK",)),
        ("Y_over_E", ("YE",)),
    ):
        passes = []
        for key in product(TASKS, MASKS, BUDGETS):
            passes.append(sum(verdicts[*key, pair] == "gain" for pair in checks))
        n = len(passes)
        matrix.append(
            (
                method,
                n * len(checks),
                sum(passes),
                n,
                passes.count(len(checks)),
                int(min(passes) == len(checks)),
            )
        )
    return text(matrix)


def standalone(controls, timing):
    rows = [
        (
            *KEY,
            "method",
            "objective",
            "readout",
            "observations",
            "updates",
            "online",
            "target",
            "value_lookups",
            "empirical",
            "pairs",
            "plan_backups",
            "pushes",
            "stat_bytes",
            "mean_bytes",
            "deploy_bytes",
            "fit_ns",
            "average_ns",
            "infer_ns_per_state",
        )
    ]
    for key in product(TASKS, MASKS, BUDGETS):
        _, v, t = key
        observations = v * t * 30
        for name, (loss, a) in methods(controls, key).items():
            empirical = loss >= 9
            pairs = loss in (2, 9, 11) or 3 <= loss <= 8
            stats = 90 * 16 if empirical or loss == 8 else 0
            info = [timing[*key, name, k] / N for k in range(3)]
            rows.append(
                (
                    *key,
                    name,
                    NAMES[loss],
                    FIXED[a % 7],
                    observations,
                    t,
                    30 * t,
                    20 * (1 + t // 28),
                    40 * t,
                    int(empirical) * observations,
                    int(pairs) * 30 * t * math.comb(v, 2),
                    0,
                    9,
                    stats,
                    WEIGHT_BYTES,
                    WEIGHT_BYTES,
                    *info[:2],
                    info[2] / 54,
                )
            )
        rows.append(
            (
                *key,
                "P",
                "local",
                "",
                observations,
                0,
                0,
                0,
                0,
                observations,
                0,
                90,
                0,
                90 * 16,
                0,
                90 * 8,
                "",
                "",
                "",
            )
        )
    return text(rows)


def analyze(entries, controls):
    timing = Counter()
    groups = results(entries, controls, True, timing)
    require(len(groups) == 12 * len(SPLITS), "blind settings")
    matrix = [SUMMARY]
    uniform = [
        (*IDENT, "method", "fits", "return", "minus_HU", "losses", "severe", "minimum")
    ]
    columns = (
        *PAIR,
        "fits",
        "mean",
        "a",
        "b",
        "median",
        "wins",
        "ties",
        "losses",
        "severe",
        "reverse",
    )
    comparisons = [
        (
            *columns,
            "low",
            "high",
            "median_low",
            "median_high",
            "upper",
            "back",
            "risk",
            "reverse_risk",
            "decision",
        )
    ]
    descriptive = [columns]
    cases = [
        (
            *PAIR,
            "panel",
            "index",
            "minimum",
            "start",
            "start_delta",
            "action",
            "reference",
            "worst_103",
        )
    ]
    for key, rows in groups.items():
        matrix.extend(means(key, rows))
        for name in rows[0][1]:
            us = [u[name] for _, u in rows]
            ds = [difference(u[name], u["HU"]) for _, u in rows]
            uniform.append(
                (
                    *key,
                    name,
                    len(rows),
                    st.fmean(us),
                    st.fmean(ds),
                    sum(x < 0 for x in ds),
                    sum(x <= -SEVERE for x in ds),
                    min(ds),
                )
            )
        for pair in PRIMARY + EXTRA:
            formal, record, case = compare(key, rows, pair)
            (comparisons if formal else descriptive).append(record)
            cases.append(case)
    return {
        "matrix.tsv": text(matrix),
        "uniform.tsv": text(uniform),
        "costs.tsv": standalone(controls, timing),
        "contrasts.tsv": text(comparisons),
        "descriptive.tsv": text(descriptive),
        "cases.tsv": text(cases),
        "decisions.tsv": recommendations(comparisons[1:]),
    }
