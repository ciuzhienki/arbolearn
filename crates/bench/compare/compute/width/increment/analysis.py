"""Paired return, harm, and elapsed time for incremental policies."""

import math
from functools import cache
from statistics import NormalDist, fmean, stdev

import verify as v
from inference import probability
from measure import render
from plan import require

ALPHA = 0.05 / 46
Z = NormalDist().inv_cdf(1 - ALPHA)
BOTH = "both"
COMPARISONS = (
    ("keep", "zero"),
    ("fixed", "zero"),
    ("fixed", "keep"),
    ("fixed", "spread"),
    ("count", "fixed"),
    ("spread", "keep"),
    ("gain", "room"),
    *(
        (name, other)
        for name in ("room", "gain")
        for other in ("keep", "fixed", "spread", "count", "zero")
    ),
)


@cache
def upper(k, n):
    """Invert the binomial probability of observing k or fewer severe losses."""
    require(0 <= k <= n, "invalid harm count")
    if k == n:
        return 1.0
    if not k:
        return -math.expm1(math.log(ALPHA) / n)
    lo, hi = k / n, 1.0
    factor = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    for _ in range(55):
        p = (lo + hi) / 2
        term = total = math.exp(factor + k * math.log(p) + (n - k) * math.log1p(-p))
        for i in range(k, 0, -1):
            term *= i * (1 - p) / ((n + 1 - i) * p)
            total += term
            if term < total * 1e-16:
                break
        if total > ALPHA:
            lo = p
        else:
            hi = p
    return hi


@cache
def critical(blocks):
    lo, hi = 0.0, 8.0
    for _ in range(55):
        x = (lo + hi) / 2
        if probability(x, blocks - 1) > 2 * ALPHA:
            lo = x
        else:
            hi = x
    return hi


def elapsed(pool, decision, key):
    table = pool.setup[0] + (pool.setup[1] if key[1] in ("gain", "stop") else 0)
    return (decision.times[0] + table / v.SIZES[pool.panel]) / 1000


def variance(values, lag):
    """Return the variance of a sum with a separate center in each panel."""
    n = len(values)
    avg = fmean(values)
    errors = [x - avg for x in values]
    total = math.fsum(x * x for x in errors)
    for h in range(1, min(lag + 1, n)):
        total += (
            2
            * (1 - h / (lag + 1))
            * math.fsum(a * b for a, b in zip(errors[h:], errors[:-h], strict=True))
        )
    return total * n / (n - 1)


def costs(pools, key):
    runs = [p.arms[key] for p in pools]
    times = [fmean(x.times[i] for x in runs) / 1000 for i in range(8)]
    sums = [sum(x.plan) for x in runs]
    menus = [k for x in runs for k in x.plan]
    n = len(pools)
    return [
        n,
        8 * n,
        32 * n,
        4 * sum(sums),
        sum(k == 0 for k in sums),
        sum(k > 0 for k in menus),
        16 * sum(16 + 2 * k for k in sums),
        sum(p.base.mask.bit_count() for p in pools),
        sum(
            x != y
            for p, d in zip(pools, runs, strict=True)
            for x, y in zip(p.base.actions, d.proposals, strict=True)
        ),
        sum(d.accepted.bit_count() for d in runs),
        fmean(elapsed(p, d, key) for p, d in zip(pools, runs, strict=True)),
        *times,
    ]


def workload(data):
    resources = []
    clocks = []
    for panel, pools in data.items():
        for b, name in pools[0].arms:
            clocks.append([panel, b, name, *costs(pools, (b, name))])
        n = len(pools)
        runs = [d for p in pools for d in p.arms.values()]
        recurrent = sum(32 + 4 * sum(d.plan) for d in runs)
        actual = sum(2 * m.n * 32 for p in pools for m in p.menus)
        resources.append(
            [
                panel,
                n,
                len(runs),
                actual,
                n * 4096,
                actual * len(pools[0].arms),
                8 * len(runs),
                recurrent,
                8 * recurrent,
                sum(p.draw_ns for p in pools),
                *pools[0].setup,
                sum(d.times[0] for d in runs),
            ]
        )
    for b in v.BUDGETS:
        for name in v.METHODS:
            clocks.append(
                [BOTH, b, name, *costs(data["blind-a"] + data["blind-b"], (b, name))]
            )
    return {
        "panels.tsv": render(
            "panel pools decisions raw_forecast_trials raw_payment_trials fitted_forecast_trials initial_rows recurrent_rows fitted_payment_trials draw_ns risk_table_ns predictive_table_ns total_decision_ns",
            resources,
        ),
        "costs.tsv": render(
            "panel budget name pools initial_rows first_rows extra_rows no_extension_pools extended_menus fitted_payment_trials w2_changes proposals accepted us_with_tables us_raw fit_us initial_search_us first_guard_us placement_us extra_search_us second_guard_us release_us",
            clocks,
        ),
    }


def actions(p, key):
    return p.zero if key[1] == "zero" else p.arms[key].actions


def quality(pools, key, label):
    hits = covered = bad = 0
    rewards = []
    regrets = []
    for p in pools:
        delta = []
        pairs = (0,) * 8 if key[1] == "zero" else p.arms[key].plan
        for m, q, x, count in zip(
            p.menus, p.labels[label], actions(p, key), pairs, strict=True
        ):
            best = max(q)
            width = 1 if key[1] == "zero" else 2 + 2 * count
            covered += any(q[j] == best for j in m.order[:width])
            hits += q[x] == best
            rewards.append(q[x])
            delta.append(best - q[x])
        regrets.extend(delta)
        bad += max(delta) > 0.5
    return [
        len(pools),
        len(rewards),
        fmean(rewards),
        fmean(regrets),
        max(regrets),
        covered,
        hits,
        bad,
    ]


def contrast(pools, b, label, name, ref):
    deltas = []
    changes = changed = losses = severe = wins = hits = 0
    worst = (0, "-", -1, -1, -1, -1)
    for p in pools:
        aa, bb = actions(p, (b, name)), actions(p, (b, ref))
        changes += aa != bb
        values = []
        for i, (q, x, y) in enumerate(zip(p.labels[label], aa, bb, strict=True)):
            margin = q[x] - q[y]
            values.append(margin)
            changed += x != y
            losses += margin < 0
            wins += margin > 0
            if -margin > worst[0]:
                worst = (-margin, p.panel, p.index, i, x, y)
        severe += min(values) < -0.5
        hits += max(values) > 0.5
        deltas.append(fmean(values))
    n = len(deltas)
    avg = fmean(deltas)
    se = stdev(deltas) / math.sqrt(n)
    all_risk = severe / n
    conditional = severe / changes if changes else None
    up = upper(severe, n)
    subset = upper(severe, changes)
    descriptive = [
        n,
        avg,
        se,
        avg - 1.959963985 * se,
        avg + 1.959963985 * se,
        sum(x > 0 for x in deltas),
        sum(x < 0 for x in deltas),
        (math.fsum(deltas) - max(deltas)) / (n - 1) if max(deltas) > 0 else avg,
        changes,
        changed,
        wins,
        losses,
        hits,
        severe,
        all_risk,
        up,
        conditional if conditional is not None else "-",
        subset,
        *worst,
    ]
    tests = (
        (avg, avg - Z * se if se else -math.inf),
        (
            max(all_risk, conditional if conditional is not None else 1.0),
            max(up, subset),
        ),
    )
    return descriptive, tests


def quality_tables(groups):
    pairs = []
    totals = []
    tests = {}
    for panel, pools in groups.items():
        for b in v.BUDGETS:
            for label in ("stable", "drift"):
                for name in ("zero", *v.METHODS):
                    totals.append(
                        [panel, b, label, name, *quality(pools, (b, name), label)]
                    )
                for name, ref in COMPARISONS:
                    row, t = contrast(pools, b, label, name, ref)
                    pairs.append([panel, b, label, name, ref, *row])
                    tests[panel, b, label, name, ref] = t
    return tests, {
        "quality.tsv": render(
            "panel budget execution method pools menus return regret worst_regret covered optimal any_regret_above_half",
            totals,
        ),
        "paired.tsv": render(
            "panel budget execution method reference pools gain se lo95 hi95 winning_pools losing_pools omit_largest_gain changed_pools changed_menus menu_wins menu_losses severe_gain_pools severe_loss_pools all_risk upper_all changed_risk upper_changed worst_loss worst_panel worst_index worst_menu chosen other",
            pairs,
        ),
    }


def gains(tests, b, label, name, refs, risk=False):
    def score(panel, which):
        values = [tests[panel, b, label, name, r][int(risk)][which] for r in refs]
        return (max if risk else min)(values)

    a, d = [score(p, 0) for p in v.BLIND]
    value = score(BOTH, 0)
    bound = score(BOTH, 1)
    passed = max(a, d, bound) < 0.05 if risk else min(a, d, bound) > 0
    return [
        b,
        label,
        name,
        "+".join(refs),
        "risk" if risk else "gain",
        a,
        d,
        value,
        bound if math.isfinite(bound) else "-",
        int(passed),
    ]


def timing(groups, b, name, reference, factor):
    parts = []
    avg_seconds = []
    rows = []
    for panel in v.BLIND:
        pools = groups[panel]

        def observed(method, group):
            key = (b, method)
            return [elapsed(p, p.arms[key], key) for p in group]

        left, right = observed(name, pools), observed(reference, pools)
        delta = [factor * y - x for x, y in zip(left, right, strict=True)]
        require(len(delta) % 16 == 0, "partial timing block")
        parts.append([fmean(delta[j : j + 16]) for j in range(0, len(delta), 16)])
        avg_seconds.append(fmean(delta))
        rows.append(
            sum(
                sum(p.arms[b, reference].plan) - sum(p.arms[b, name].plan)
                for p in pools
            )
            * 4
        )
    total = sum(map(len, parts))
    avg = fmean(avg_seconds)
    thresholds = []
    for lag in (0, 4, 16):
        var = math.fsum(variance(y, lag) for y in parts)
        se = math.sqrt(max(0.0, var)) / total
        thresholds.append(avg - critical(len(parts[0])) * se if se else -math.inf)
    robust = min(*avg_seconds, *thresholds[1:]) > 0
    if factor == 1:
        robust = robust and min(rows) > 0
    test = [
        b,
        "both",
        name,
        reference,
        "faster" if factor == 1 else "within_2pct",
        *avg_seconds,
        avg,
        thresholds[1] if math.isfinite(thresholds[1]) else "-",
        int(robust),
    ]
    return test, [
        b,
        name,
        reference,
        factor,
        *avg_seconds,
        avg,
        *thresholds,
        *rows,
        int(robust),
    ]


def tables(data):
    groups = {p: data[p] for p in v.BLIND}
    groups[BOTH] = groups["blind-a"] + groups["blind-b"]
    contrasts, reports = quality_tables(groups)
    tests = []
    clocks = []
    for b in v.BUDGETS:
        for label in ("stable", "drift"):
            for name in ("room", "gain"):
                for refs in (("keep",), ("fixed", "spread", "count")):
                    tests.append(gains(contrasts, b, label, name, refs))
                for ref in ("keep", "fixed"):
                    tests.append(gains(contrasts, b, label, name, [ref], risk=True))
            tests.append(gains(contrasts, b, label, "gain", ["room"]))
        for name, ref, scale in (
            ("room", "fixed", 1.02),
            ("gain", "fixed", 1.02),
            ("stop", "gain", 1.0),
            ("fixed-stop", "fixed", 1.0),
            ("stop", "fixed-stop", 1.02),
        ):
            test, row = timing(groups, b, name, ref, scale)
            tests.append(test)
            clocks.append(row)
    require(len(tests) == 46, "test family")
    return {
        **reports,
        **workload(data),
        "tests.tsv": render(
            "budget execution method reference test panel_a panel_b combined corrected_bound pass",
            tests,
        ),
        "timing.tsv": render(
            "budget method reference factor margin_a_us margin_b_us margin_us lower_l0 lower_l4 lower_l16 saved_rows_a saved_rows_b pass",
            clocks,
        ),
    }
