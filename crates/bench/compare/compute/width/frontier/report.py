"""Paired world statistics, per-reference and union harm, and serial costs."""

import math
from functools import cache
from statistics import NormalDist, fmean, stdev

from study import BLIND, BUDGETS, CASES, CONTROLS, PANELS, methods, require, table

ALPHA = 0.05 / 48
Z = NormalDist().inv_cdf(1 - ALPHA)


@cache
def upper(events, n):
    require(0 <= events <= n, "invalid risk count")
    if events == n:
        return 1.0
    if not events:
        return -math.expm1(math.log(ALPHA) / n)
    low, high = events / n, 1.0
    constant = math.log(math.comb(n, events))
    for _ in range(54):
        p = (low + high) / 2
        mass = total = math.exp(
            constant + events * math.log(p) + (n - events) * math.log1p(-p)
        )
        for j in range(events, 0, -1):
            mass *= j * (1 - p) / ((n + 1 - j) * p)
            total += mass
            if mass < 1e-16 * total:
                break
        if total > ALPHA:
            low = p
        else:
            high = p
    return high


def finite(values, r):
    require(min(values) >= -r, "invalid return limit")
    if min(values) == -r:
        return -r
    total = math.fsum(math.log1p(d / r) for d in values)
    return max(-r, r * math.expm1((total + math.log(ALPHA)) / len(values)) - 1e-10)


def halves(values):
    n = len(values) // 2
    require(n * 2 == len(values), "unequal panels")
    return values[:n], values[n:]


def observed(d, r):
    a, b = map(fmean, halves(d))
    n = len(d)
    mean = fmean(d)
    se = stdev(d) / math.sqrt(n)
    lower = mean - Z * se
    strict = finite(d, r)
    trimmed = (math.fsum(d) - max(d)) / (n - 1)
    ok = min(a, b, trimmed, lower, se) > 0 and sum(v != 0 for v in d) >= 30
    return [
        a,
        b,
        mean,
        mean - 1.96 * se,
        mean + 1.96 * se,
        lower,
        strict,
        trimmed,
        ok,
        ok and strict > 0,
    ]


def variance(values, lag):
    # Estimate the variance of the sum in actual collection order, separately by panel.
    mean = fmean(values)
    centered = [x - mean for x in values]
    result = math.fsum(x * x for x in centered)
    for j in range(1, lag + 1):
        result += (
            2
            * (1 - j / (lag + 1))
            * math.fsum(x * y for x, y in zip(centered[:-j], centered[j:], strict=True))
        )
    return max(result, 0.0)


def clock(d, lag):
    first, second = halves(d)
    se = math.sqrt(variance(first, lag) + variance(second, lag)) / len(d)
    low = fmean(d) - Z * se
    return low, min(se, low, fmean(first), fmean(second)) > 0


def budgets(pairs, b):
    raw = [v.rows - u.rows for u, v in pairs]
    se = stdev(raw) / math.sqrt(len(raw))
    low = fmean(raw) - Z * se
    bounded = finite(raw, b)
    calls = min(low if se else bounded, *map(fmean, halves(raw))) > -1
    times = [(v.ns - u.ns) / 1000 for u, v in pairs]
    net = [((v.ns - v.setup) - (u.ns - u.setup)) / 1000 for u, v in pairs]
    margin = [(1.05 * (v.ns - v.setup) - (u.ns - u.setup)) / 1000 for u, v in pairs]
    without, _ = clock(net, 8)
    net8, netpass8 = clock(margin, 8)
    net16, netpass16 = clock(margin, 16)
    allowed = [(1.05 * v.ns - u.ns) / 1000 for u, v in pairs]
    t0, _ = clock(times, 8)
    t8, pass8 = clock(allowed, 8)
    t16, pass16 = clock(allowed, 16)
    return [
        fmean(raw),
        low,
        bounded,
        (low if se else bounded) + 1,
        fmean(times),
        t0,
        t8,
        t16,
        pass8 != pass16,
        fmean(net),
        without,
        net8,
        net16,
        netpass8 and netpass16,
        calls,
        pass8 and pass16,
    ]


def harm(pairs, cap):
    any_change = [any(u.action != v.action for v in others) for u, others in pairs]
    losses = [max(u.loss - v.loss for v in others) for u, others in pairs]
    severe = [x for x in losses if 2 * x > cap]
    count = len(severe)
    n = len(losses)
    changed = sum(any_change)
    all_limit = upper(count, n)
    changed_limit = upper(count, changed)
    return [
        n,
        changed,
        count,
        count / n,
        count / changed if changed else "-",
        all_limit,
        changed_limit,
        max(losses) / cap,
        fmean(sorted(losses, reverse=True)[: math.ceil(n / 20)]) / cap,
        fmean(severe) / cap if count else "-",
        max(all_limit, changed_limit) < 0.05,
    ]


def describe(runs, cap):
    head = (
        len(runs),
        fmean(r.loss for r in runs) / cap,
        sum(r.loss == 0 for r in runs),
    )
    menu = (
        (
            fmean(r.miss for r in runs) / cap,
            fmean(r.loss - r.miss for r in runs) / cap,
            sum(r.miss == 0 for r in runs),
        )
        if runs[0].rows
        else ("-", "-", "-")
    )
    return [
        *head,
        *menu,
        sum(r.proof for r in runs),
        *[fmean(v) for v in zip(*[tuple(r)[4:10] for r in runs], strict=True)],
        fmean(r.setup for r in runs) / 1000,
        fmean(r.ns for r in runs) / 1000,
    ]


def report(data, winners):
    metrics, paired, risk, costs, decisions, cases = [], [], [], [], [], []
    readouts = []
    for task, cap in CASES:
        for b in BUDGETS:
            key = task, cap, b
            names = methods(*key, winners)
            for k in ["Native", "Read", "Play"]:
                names[k + "Other"] = names[k]
            results = {}
            checks = {}
            for name, code in names.items():
                both = []
                for panel in BLIND:
                    samples = data[panel][*key, name]
                    require(len(samples) == PANELS[panel], "blind size")
                    metrics.append([*key, name, code, panel, *describe(samples, cap)])
                    both.extend(samples)
                metrics.append([*key, name, code, "both", *describe(both, cap)])
                results[name] = both
            for k in ("Play", "Native", "Read"):
                first, second = results[k], results[k + "Other"]
                if k == "Read":
                    first, second = second, first
                pairs = list(zip(first, second, strict=True))
                gain = [(u.loss - v.loss) / cap for u, v in pairs]
                readouts.append(
                    [
                        *key,
                        k,
                        names[k],
                        sum(u.action != v.action for u, v in pairs),
                        fmean(gain),
                        sum(x > 0 for x in gain),
                        sum(x < 0 for x in gain),
                        min(gain),
                        fmean(v.ns - u.ns for u, v in pairs) / 1000,
                    ]
                )
            target = results["Dynamic"]
            for name, samples in results.items():
                if name == "Dynamic":
                    continue
                pairs = list(zip(target, samples, strict=True))
                gains = [(v.loss - u.loss) / cap for u, v in pairs]
                both = [
                    x
                    for x, (u, v) in zip(gains, pairs, strict=True)
                    if u.rows == v.rows == b
                ]
                r = 65536 / cap + (7 if task == "route" else 13)
                test = observed(gains, r)
                paired.append(
                    [
                        *key,
                        name,
                        *test,
                        sum(x > 0 for x in gains),
                        sum(x < 0 for x in gains),
                        len(both),
                        fmean(both) if both else "-",
                    ]
                )
                i = min(range(len(gains)), key=gains.__getitem__)
                u, v = pairs[i]
                cases.append(
                    [
                        *key,
                        name,
                        BLIND[i // PANELS[BLIND[0]]],
                        u.index,
                        u.action,
                        v.action,
                        u.loss / cap,
                        v.loss / cap,
                        gains[i],
                    ]
                )
                cost = budgets(pairs, b)
                if name != "Zero":
                    costs.append([*key, name, *cost])
                checks[name] = test[-2], test[-1], name == "Zero" or all(cost[-2:])
            for family, refs in CONTROLS.items():
                passes = []
                for label in [*refs, "Union"]:
                    group = refs if label == "Union" else [label]
                    events = [
                        (u, [results[k][i] for k in group])
                        for i, u in enumerate(target)
                    ]
                    for panel, subset in zip(
                        (*BLIND, "both"), (*halves(events), events), strict=True
                    ):
                        line = harm(subset, cap)
                        risk.append([*key, family, label, panel, *line])
                        if panel == "both":
                            passes.append(line[-1])
                gains, strict, prices = [
                    all(checks[n][j] for n in refs) for j in range(3)
                ]
                decisions.append(
                    [
                        *key,
                        family,
                        gains,
                        strict,
                        all(passes),
                        prices,
                        gains and all(passes) and prices,
                    ]
                )
    return {
        "readout.tsv": table(
            "task cap b tuning code changed read_gain wins losses worst extra_us",
            readouts,
        ),
        "metrics.tsv": table(
            "task cap b method code panel n regret hits missed selection covered proofs width rows visits terminals slots checked setup_us total_us",
            metrics,
        ),
        "paired.tsv": table(
            "task cap b ref a b_panel gain lo95 hi95 low bounded trimmed return_pass finite_pass wins losses both_full full_gain",
            paired,
        ),
        "risk.tsv": table(
            "task cap b claim ref panel n changed severe rate conditional upper upper_changed worst tail5 mean_severe pass",
            risk,
        ),
        "costs.tsv": table(
            "task cap b ref saved_rows rows_low rows_bounded allowance_low saved_us time_low allowed8 allowed16 unstable net_saved_us net_low net8 net16 net_pass rows_pass clock_pass",
            costs,
        ),
        "gates.tsv": table(
            "task cap b claim return_pass finite_pass harm_pass cost_pass approximate_joint",
            decisions,
        ),
        "cases.tsv": table(
            "task cap b ref panel index chosen other regret other_regret gain", cases
        ),
    }
