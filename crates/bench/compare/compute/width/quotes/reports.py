"""Paired tests and sensitivity to query and synchronization prices."""

import math
import statistics
from statistics import fmean

from diagram import LAWS, LAYOUTS, UNIT, check, plan
from panels import METHODS

TAIL = 0.05 / 12
Z = statistics.NormalDist().inv_cdf(1 - TAIL)
REFERENCES = ("static", "once", "blocks")
PAIR = (*REFERENCES, "first", "rebuild")


def format_row(headers, rows):
    def field(x):
        if isinstance(x, float):
            check(math.isfinite(x), "nonfinite statistic")
            return f"{x:.11g}"
        if isinstance(x, bool):
            return str(int(x))
        return str(x)

    return (
        "\n".join(
            ["\t".join(headers.split()), *("\t".join(map(field, row)) for row in rows)]
        )
        + "\n"
    )


def count_test(values, radius):
    check(values and all(-radius <= d <= radius for d in values), "invalid savings")
    n = len(values)
    error = statistics.stdev(values) / math.sqrt(n)
    normal = fmean(values) - Z * error
    if -radius in values:
        lower = -radius
    else:
        a = math.fsum(math.log1p(x / radius) for x in values) + math.log(TAIL)
        lower = radius * math.expm1(a / n)
    return normal, lower, min(normal, lower, error) > 0


def block_variance(values, lag):
    check(len(values) % 16 == 0, "incomplete time block")
    means = [fmean(values[i : i + 16]) for i in range(0, len(values), 16)]
    n = len(means)
    check(n > lag, "not enough time blocks")
    center = fmean(means)
    x = [v - center for v in means]
    scale = math.fsum(v * v for v in x)
    scale += math.fsum(
        2 * (1 - t / (lag + 1)) * math.fsum(x[i] * x[i - t] for i in range(t, n))
        for t in range(1, lag + 1)
    )
    return scale / (n * (n - 1))


def clock_test(a, b):
    average = (fmean(a) + fmean(b)) / 2
    limits = []
    for lag in (4, 8):
        va, vb = block_variance(a, lag), block_variance(b, lag)
        limits.append(
            average - 3 * math.sqrt((va + vb) / 4) if min(va, vb) > 0 else None
        )
    return [v if v is not None else "-" for v in limits], all(
        v is not None and v > 0 for v in limits
    )


def split(values):
    check(len(values) == 1024, "incomplete blind panel")
    return values[:512], values[512:]


def costs(runs):
    worst = max(runs, key=lambda r: r.regret)
    slow = max(runs, key=lambda r: r.ns)
    clocks = sorted(r.clock for r in runs)
    return [
        len(runs),
        fmean(r.value / UNIT for r in runs),
        sum(r.regret > 0 for r in runs),
        fmean(r.regret / UNIT for r in runs),
        worst.regret / UNIT,
        max(r.gap for r in runs) / UNIT,
        worst.case.panel,
        worst.case.index,
        *[
            fmean(getattr(r, key) for r in runs)
            for key in ("calls", "quotes", "rounds", "waves", "updates")
        ],
        fmean(clocks),
        statistics.median(clocks),
        clocks[math.ceil(0.99 * len(clocks)) - 1],
        slow.clock,
        slow.case.panel,
        slow.case.index,
        fmean(r.service for r in runs),
    ]


def paired(current, other):
    check(
        all(x.case == y.case for x, y in zip(current, other, strict=True)),
        "unpaired maps",
    )
    call = [y.calls - x.calls for x, y in zip(current, other, strict=True)]
    service = [y.service - x.service for x, y in zip(current, other, strict=True)]
    cost_a, cost_b = map(fmean, split(call))
    service_a, service_b = map(fmean, split(service))
    normal, bounded, cp = count_test(call, len(plan(current[0].case.layout).order))
    limits, tp = clock_test(*split(service))
    cp = cp and min(cost_a, cost_b) > 0
    tp = tp and min(service_a, service_b) > 0
    return [
        cost_a,
        cost_b,
        fmean(call),
        normal,
        bounded,
        cp,
        service_a,
        service_b,
        fmean(service),
        *limits,
        tp,
    ]


def crossing(current, reference):
    def delta(attr):
        return fmean(
            getattr(x, attr) - getattr(y, attr)
            for x, y in zip(current, reference, strict=True)
        )

    extra = delta("clock")
    calls = -delta("calls")
    fees = -delta("quotes")
    rounds = delta("rounds")
    waves = delta("waves")

    def threshold(r=0, w=0):
        return (extra + r * rounds + w * waves) / calls if calls > 0 else "-"

    return [
        calls,
        fees,
        extra,
        rounds,
        waves,
        threshold(),
        threshold(100),
        threshold(w=100),
        threshold(1000),
    ]


def statistics_tables(groups):
    metrics = []
    comparison = []
    boundaries = []
    verdict = []
    for layout in LAYOUTS:
        for law in LAWS:
            key = layout, law
            by_arm = {name: groups[layout, law, name] for name in METHODS}
            passes = []
            for arm, runs in by_arm.items():
                check(len(runs) == 1024, "incomplete group")
                metrics.append([*key, arm, *costs(runs)])
                if arm != "static":
                    boundaries.append([*key, arm, *crossing(runs, by_arm["static"])])
            for peer in PAIR:
                result = paired(by_arm["whole"], by_arm[peer])
                comparison.append([*key, peer, *result])
                if peer in REFERENCES:
                    passes.append((result[5], result[-1]))
            verdict.append(
                [*key, all(row[0] for row in passes), all(row[1] for row in passes)]
            )
    return {
        "measures": format_row(
            "layout law method n value suboptimal regret max_regret max_bound worst_panel worst_index calls fees rounds waves updates ns median_ns p99_ns slow_ns slow_panel slow_index service_ns",
            metrics,
        ),
        "paired": format_row(
            "layout law peer a_calls b_calls calls normal_lower bounded_lower counts_pass a_service b_service service lag4_lower lag8_lower service_pass",
            comparison,
        ),
        "rates": format_row(
            "layout law method saved_calls saved_fees extra_ns extra_rounds extra_waves price round_100 wave_100 round_1000",
            boundaries,
        ),
        "summary": format_row("layout law calls service", verdict),
    }
