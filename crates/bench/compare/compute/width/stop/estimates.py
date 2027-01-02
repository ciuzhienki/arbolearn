"""Risk of the common decision and paired time savings from omitted pairs."""

import itertools
import math
from functools import cache
from statistics import NormalDist, fmean, stdev
from typing import NamedTuple

import audit as a
from analysis import variance
from inference import probability
from measure import render
from plan import require
from policy import FULL

ALPHA = 0.05 / 32
Z = NormalDist().inv_cdf(1 - ALPHA)
BOTH = "both"


@cache
def critical():
    lo, hi = 0.0, 8.0
    for _ in range(55):
        t = (lo + hi) / 2
        if probability(t, 22) > 2 * ALPHA:
            lo = t
        else:
            hi = t
    return hi


@cache
def upper(k, n):
    """Invert the binomial probability using positive terms from k down to zero."""
    require(0 <= k <= n, "invalid events")
    if k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(ALPHA) / n)
    lo, hi = k / n, 1.0
    coefficient = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n + 1 - k)
    for _ in range(55):
        p = (lo + hi) / 2
        term = total = math.exp(
            coefficient + k * math.log(p) + (n - k) * math.log1p(-p)
        )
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


class Outcome(NamedTuple):
    gain: float
    mean: float
    zero: float
    regret: float
    hits: int
    changed: int
    zero_changed: int
    zero_severe: bool
    severe_gain: bool
    severe: bool
    predicted: float
    worst: tuple


def outcome(pool, label):
    data = pool.labels[label]
    chosen = pool.final.chosen
    base = pool.base.chosen
    values = [q[x] for q, x in zip(data, chosen, strict=True)]
    zero = [q[x] for q, x in zip(data, pool.zero, strict=True)]
    differences = [v - q[x] for v, q, x in zip(values, data, base, strict=True)]
    regrets = [max(q) - v for v, q in zip(values, data, strict=True)]
    j = differences.index(min(differences))
    return Outcome(
        fmean(differences),
        fmean(values),
        fmean(zero),
        fmean(regrets),
        regrets.count(0),
        sum(x != y for x, y in zip(chosen, base, strict=True)),
        sum(x != y for x, y in zip(chosen, pool.zero, strict=True)),
        any(x - y > 0.5 for x, y in zip(zero, values, strict=True)),
        max(differences) > 0.5,
        min(differences) < -0.5,
        (FULL - pool.final.survival) / FULL,
        (-differences[j], pool.panel, pool.index, j, chosen[j], base[j]),
    )


def quality(items):
    n = len(items)
    gains = [x.gain for x in items]
    avg = fmean(gains)
    se = stdev(gains) / math.sqrt(n)
    bound = avg - Z * se if se else -math.inf
    changed = sum(x.changed > 0 for x in items)
    k = sum(x.severe for x in items)
    rate = k / changed if changed else 1.0
    all_hi, conditional = upper(k, n), upper(k, changed)
    zero_k = sum(x.zero_severe for x in items)
    zero_changed = sum(x.zero_changed > 0 for x in items)
    zero_upper = upper(zero_k, zero_changed)
    worst = max(x.worst for x in items)
    value = fmean(x.mean for x in items)
    adjusted = (math.fsum(gains) - max(gains) - 9) / n if max(gains) > 0 else avg
    row = [
        n,
        value,
        value - avg,
        fmean(x.zero for x in items),
        fmean(x.regret for x in items),
        sum(x.hits for x in items),
        avg,
        se,
        bound if se else "-",
        adjusted,
        sum(x > 0 for x in gains),
        sum(x < 0 for x in gains),
        sum(x.changed for x in items),
        changed,
        sum(x.severe_gain for x in items),
        k,
        k / n,
        all_hi,
        rate if changed else "-",
        conditional,
        fmean(x.predicted for x in items),
        zero_changed,
        zero_k,
        upper(zero_k, n),
        zero_upper,
        *worst,
    ]
    return row, (avg, bound, rate, max(all_hi, conditional))


def quality_tables(groups):
    rows = []
    tests = []
    for law, prior, label in itertools.product(a.LAWS, a.LAWS, ("stable", "drift")):
        datasets = [groups.quality[p, law, prior, label] for p in a.PANELS]
        metrics = []
        for panel, entries in zip(
            (*a.PANELS, BOTH), [*datasets, datasets[0] + datasets[1]], strict=True
        ):
            row, values = quality(entries)
            rows.append([panel, law, prior, label, *row])
            metrics.append(values)
        x, y, z = metrics
        gain = min(x[0], y[0], z[1]) > 0
        risk = max(x[2], y[2], z[3]) < 0.05
        tests.append(
            [
                law,
                prior,
                label,
                x[0],
                y[0],
                z[0],
                z[1] if math.isfinite(z[1]) else "-",
                int(gain),
                x[2],
                y[2],
                z[2],
                z[3],
                int(risk),
                int(gain and risk),
            ]
        )
    return {
        "quality.tsv": render(
            "panel law prior label pools value w2 zero regret optimal_hits gain se lower worst_substitution winning losing changed_menus changed_pools severe_wins severe_losses risk upper changed_risk changed_upper assumed_risk changed_vs_zero severe_vs_zero upper_vs_zero changed_upper_vs_zero worst_loss worst_panel worst_index worst_menu chosen reference",
            rows,
        ),
        "tests.tsv": render(
            "law prior label gain_a gain_b gain gain_lower gain_pass changed_risk_a changed_risk_b changed_risk risk_upper risk_pass quality_pass",
            tests,
        ),
    }


def blocks(values):
    require(len(values) % 16 == 0 and len(values) >= 32, "partial blocks")
    return [fmean(values[i : i + 16]) for i in range(0, len(values), 16)]


def var_mean(series, lag, pooled):
    """Apply one kernel to every linear contrast without joining the panels."""
    n = sum(map(len, series))
    if not pooled:
        return math.fsum(variance(panel, lag) for panel in series) / n**2
    center = fmean(itertools.chain.from_iterable(series))
    total = 0.0
    for panel in series:
        errors = [x - center for x in panel]
        for h in range(min(lag + 1, len(panel))):
            weight = 1 if h == 0 else 2 * (1 - h / (lag + 1))
            total += weight * math.fsum(
                errors[i] * errors[i - h] for i in range(h, len(errors))
            )
    return total * n / (n - 1) / n**2


def residual(full, short, ratio):
    return [
        [s - ratio * f for f, s in zip(u, v, strict=True)]
        for u, v in zip(full, short, strict=True)
    ]


def lower(full, short, lag, pooled=False):
    """Invert the one-sided Student test on S - r F to bound 1 - S/F."""
    x = fmean(itertools.chain.from_iterable(full))
    y = fmean(itertools.chain.from_iterable(short))
    t = critical()
    vx = var_mean(full, lag, pooled)
    vy = var_mean(short, lag, pooled)
    diff = var_mean(residual(full, short, 1), lag, pooled)
    cov = (vx + vy - diff) / 2
    aa = x * x - t * t * vx
    bb = x * y - t * t * cov
    cc = y * y - t * t * vy
    if aa <= 0:
        return -math.inf
    # Expand the discriminant around the variance at the estimated ratio to reduce cancellation.
    disc = (
        t
        * t
        * (x * x * vy + y * y * vx - 2 * x * y * cov - t * t * (vx * vy - cov * cov))
    )
    require(
        disc >= -1e-12 * max(1.0, abs(bb * bb), abs(aa * cc)), "negative discriminant"
    )
    endpoint = (bb + math.sqrt(max(0.0, disc))) / aa
    direct = var_mean(residual(full, short, 0.98), lag, pooled)
    margin = 0.98 * x - y - t * math.sqrt(max(0.0, direct))
    if abs(margin) > 1e-7 * max(1.0, x):
        require((endpoint < 0.98) == (margin > 0), "direct timing test disagrees")
    return 1 - endpoint


def saving(full, short):
    return 1 - fmean(short) / fmean(full)


def panel_costs(groups, active, count):
    rows = []
    for host, panel in itertools.product(active, a.PANELS):
        decisions = [
            row
            for c in range(8)
            for m in range(2)
            for row in groups.clocks[host, panel, c, m]
        ]
        n = len(decisions)
        require(n == 16 * count, "decision count")
        recurrent = sum(32 + r[-1] for r in decisions)
        warm = [groups.warm[host, panel, i] for i in range(8)]
        forecasts = sum(groups.forecasts[panel, l] for l in a.LAWS)
        rows.append(
            [
                host,
                panel,
                count * 2,
                n,
                forecasts,
                count * 8192,
                forecasts * 8,
                recurrent * 8,
                8 * n,
                recurrent,
                groups.draw[host, panel],
                sum(w[0] for w in warm),
                sum(w[1] for w in warm),
                sum(r[0] for r in decisions),
                sum(r[1] for r in decisions),
                sum(r[2] for r in decisions),
            ]
        )
    return render(
        "host panel pools decisions raw_forecast_trials raw_payment_trials fitted_forecast_trials fitted_payment_trials initial_rows recurrent_rows draw_ns warm_setup_ns warm_release_ns cold_setup_ns cold_release_ns decision_ns",
        rows,
    )


def work(groups, host, panel, c, method):
    law, prior, mode = a.CELLS[c]
    data = groups.clocks[host, panel, c, method]
    count = len(data)
    sums = [sum(field) for field in zip(*data, strict=True)]
    actual = [0, 0]
    common = maximum = 0.0
    if mode == "warm":
        hot = [groups.warm[host, panel, c // 2 * 2 + m] for m in range(2)]
        actual = hot[method]
        common = fmean(map(sum, hot)) / count
        maximum = max(map(sum, hot)) / count
    elapsed = [(r[0] + r[1] + r[2] + common) / 1000 for r in data]
    stages = [x / count / 1000 for x in sums[:10]]
    saved = 32 * count - sums[-1]
    row = [
        host,
        panel,
        law,
        prior,
        mode,
        a.METHODS[method],
        count,
        groups.single[panel, law],
        8 * count,
        32 * count,
        sums[-1],
        saved,
        sum(r[-1] == 0 for r in data),
        *actual,
        common / 1000,
        *stages,
        sum(stages[6:9]),
        fmean(elapsed),
    ]
    return row, elapsed, (common / 1000, maximum / 1000), saved


def time_tables(groups, active):
    rows = []
    checks = []
    for host, c in itertools.product(active, range(8)):
        full = []
        short = []
        raw_full = []
        raw_short = []
        max_full = []
        max_short = []
        saved = []
        for panel in a.PANELS:
            for method in range(2):
                row, values, (charge, maximum), fewer = work(
                    groups, host, panel, c, method
                )
                rows.append(row)
                pair = blocks(values)
                (full if method == 0 else short).append(pair)
                (raw_full if method == 0 else raw_short).append(
                    [x - charge for x in pair]
                )
                (max_full if method == 0 else max_short).append(
                    [x - charge + maximum for x in pair]
                )
                if method == 1:
                    saved.append(fewer)
        first, second = (saving(x, y) for x, y in zip(full, short, strict=True))
        left = fmean(itertools.chain.from_iterable(full))
        right = fmean(itertools.chain.from_iterable(short))
        limits = [lower(full, short, l) for l in (0, 4, 16)]
        gate = min(first, second, *limits[1:])
        supported = gate > 0 and min(saved) > 0
        practical = gate > 0.02 and min(saved) > 0
        bounds = [
            *limits,
            lower(full, short, 16, True),
            min(lower(raw_full, raw_short, l) for l in (4, 16)),
            min(lower(max_full, max_short, l) for l in (4, 16)),
        ]
        checks.append(
            [
                host,
                *a.CELLS[c],
                left,
                right,
                first,
                second,
                1 - right / left,
                *(x if math.isfinite(x) else "-" for x in bounds),
                *saved,
                int(supported),
                int(practical),
            ]
        )
    return {
        "costs.tsv": render(
            "host panel law prior mode policy pools single_precision_pools initial_rows first_rows extra_rows saved_rows no_extension_pools warm_setup_ns warm_release_ns common_warm_us cold_setup_us cold_release_us decision_us fit_us initial_search_us first_guard_us schedule_us extra_search_us final_guard_us release_us extension_us charged_us",
            rows,
        ),
        "timing.tsv": render(
            "host law prior mode full_us stop_us saving_a saving_b saving lower_l0 lower_l4 lower_l16 lower_pooled_l16 lower_without_warm lower_larger_warm saved_rows_a saved_rows_b faster practical",
            checks,
        ),
    }


def tables(groups, active, count):
    return {
        **quality_tables(groups),
        **time_tables(groups, active),
        "panels.tsv": panel_costs(groups, active, count),
    }
