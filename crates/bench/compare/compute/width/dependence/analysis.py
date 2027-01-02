"""Paired pool contrasts, simultaneous gates, and complete decision clocks."""

import math
import statistics
import sys
from functools import cache
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from inference import probability
from measure import render
from plan import require
from reference import BLIND, COUNTS, FIXED, LABELS, METHODS, policy

ALPHA = 0.05 / 56
CRITICAL = statistics.NormalDist().inv_cdf(1 - ALPHA)
mean = statistics.fmean
BOTH = "both"


def rate(k, n):
    return k / n if n else "-"


@cache
def upper(k, n):
    """Invert the binomial tail for independent pools."""
    require(0 <= k <= n, "invalid risk sample")
    if k == n:
        return 1.0
    if not k:
        return -math.expm1(math.log(ALPHA) / n)
    constant = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    lo, hi = k / n, 1.0
    for _ in range(54):
        p = (lo + hi) / 2
        mass = total = math.exp(constant + k * math.log(p) + (n - k) * math.log1p(-p))
        for i in range(k, 0, -1):
            mass *= i * (1 - p) / ((n + 1 - i) * p)
            total += mass
            if mass < 1e-16 * total:
                break
        if total > ALPHA:
            lo = p
        else:
            hi = p
    return hi


def rewards(pool, name, label):
    return tuple(
        q[j] for q, j in zip(pool.labels[label], pool.arms[name].actions, strict=True)
    )


def average(group, name):
    return mean(mean(rewards(p, name, "stable")) for p in group)


def select(panels):
    rows = []
    selected = {}
    for cell, dev in panels["dev"].items():
        val = panels["validation"][cell]
        scores = {name: (average(dev, name), average(val, name)) for name in FIXED}
        top = sorted(FIXED, key=lambda name: -scores[name][0])[:2]
        selected[cell] = min(top, key=lambda name: (-scores[name][1], name))
        for name in FIXED:
            rows.append(
                [
                    *cell,
                    name,
                    *scores[name],
                    int(name in top),
                    int(selected[cell] == name),
                ]
            )
    return selected, render(
        "condition B method development validation advanced selected", rows
    )


def amortized(p, name):
    if name == "zero":
        return 0.0

    return sum(p.table_ns[: 2 if name == "gain" else 1]) / COUNTS[p.panel]


def elapsed(p, name):
    return (p.arms[name].times[0] + amortized(p, name)) / 1000


def costs(pools, name):
    runs = [p.arms[name] for p in pools]
    active = sum(sum(w > 0 for w in d.widths) for d in runs)
    offers = sum(sum(d.widths) for d in runs)
    forecast = sum(32 * m.n for p in pools for m in p.rows)
    times = [mean(d.times[i] for d in runs) / 1000 for i in range(6)]
    return [
        len(pools),
        forecast,
        16 * offers,
        8 * len(pools),
        2 * offers,
        2 * offers,
        8 * len(pools) - active,
        mean(elapsed(p, name) for p in pools),
        mean(amortized(p, name) for p in pools) / 1000,
        *times,
        1 - mean(d.survival for d in runs) / policy.FULL,
    ]


def quality(pools, name, label):
    regret = []
    actual = []
    covered = hits = bad = 0
    for p in pools:
        run = p.arms[name]
        loss = []
        for m, w, action, q in zip(
            p.rows, run.widths, run.actions, p.labels[label], strict=True
        ):
            best = max(q)
            hits += q[action] == best
            covered += any(q[i] == best for i in m.order[: w or 1])
            loss.append(best - q[action])
            actual.append(q[action])
        bad += max(loss) > 0.5
        regret.extend(loss)
    return [
        len(pools),
        mean(actual),
        mean(regret),
        covered,
        hits,
        sum(x > 0.5 for x in regret),
        bad,
        max(regret),
    ]


def contrast(pools, label, name, control):
    delta = []
    losses = []
    changed = []
    plans = switches = steps = positive = negative = harmed = helped = best = 0
    worst = (0, "-", -1, -1, -1, -1)
    for p in pools:
        a, b = p.arms[name], p.arms[control]
        plans += a.widths != b.widths
        steps += sum(x > 0 and y == 0 for x, y in zip(a.widths, b.widths, strict=True))
        changed.append(a.actions != b.actions)
        margins = []
        for j, (q, x, y) in enumerate(
            zip(p.labels[label], a.actions, b.actions, strict=True)
        ):
            d = q[x] - q[y]
            margins.append(d)
            switches += x != y
            positive += d > 0
            negative += d < 0
            harmed += d < -0.5
            helped += d > 0.5
            if -d > worst[0]:
                worst = (-d, p.panel, p.index, j, x, y)
        losses.append(min(margins) < -0.5)
        best += max(margins) > 0.5
        delta.append(mean(margins))
    m = mean(delta)
    half = 1.95996398454 * statistics.stdev(delta) / math.sqrt(len(delta))
    k, c, n = sum(losses), sum(changed), len(delta)
    row = [
        name,
        control,
        n,
        m,
        m - half if half else "-",
        m + half if half else "-",
        plans,
        steps,
        c,
        switches,
        positive,
        negative,
        harmed,
        helped,
        k,
        best,
        rate(k, n),
        rate(k, c),
        *worst,
    ]
    return row, delta, losses, changed


def mean_gate(values):
    require(len(values) % 2 == 0, "unequal blind panels")
    half = len(values) // 2
    a, b = mean(values[:half]), mean(values[half:])
    avg = mean(values)
    se = statistics.stdev(values) / math.sqrt(len(values))
    lower = avg - CRITICAL * se
    return [
        len(values),
        avg,
        lower if se else "-",
        a,
        b,
        int(se > 0 and min(a, b, lower) > 0),
    ]


def risk_gate(losses, denominator):
    half = len(losses) // 2
    a, b = (
        rate(sum(losses[i : i + half]), sum(denominator[i : i + half]))
        for i in (0, half)
    )
    k, n = sum(losses), sum(denominator)
    limit = upper(k, n)
    return [
        n,
        rate(k, n),
        limit if n else "-",
        a,
        b,
        int(limit < 0.05 and "-" not in (a, b) and max(a, b) < 0.05),
    ]


def variance(blocks, lag):
    center = mean(blocks)
    residual = [v - center for v in blocks]
    n = len(blocks)
    result = math.fsum(x * x for x in residual)
    for h in range(1, lag + 1):
        result += (
            2
            * (1 - h / (lag + 1))
            * math.fsum(x * y for x, y in zip(residual[h:], residual[:-h], strict=True))
        )
    # Independently sum squared moving sums with zero padding at both ends.
    padded = [0.0] * lag + residual + [0.0] * lag
    check = math.fsum(
        math.fsum(padded[i : i + lag + 1]) ** 2 for i in range(n + lag)
    ) / (lag + 1)
    require(
        math.isclose(result, check, rel_tol=1e-10, abs_tol=1e-15), "clock covariance"
    )
    return check * n / (n - 1)


@cache
def critical(df):
    lo, hi = 0.0, 8.0
    for _ in range(55):
        m = (lo + hi) / 2
        if probability(m, df) > 2 * ALPHA:
            lo = m
        else:
            hi = m
    return hi


def timing(pools, control, multiplier, lag):
    parts = {p: [] for p in BLIND}
    for p in pools:
        parts[p.panel].append(multiplier * elapsed(p, control) - elapsed(p, "count"))
    lanes = []
    for row in parts.values():
        require(len(row) % 32 == 0 and len(row) > 32, "incomplete timing block")
        lanes.append([mean(row[i : i + 32]) for i in range(0, len(row), 32)])
    n = len(lanes[0])
    require(n == len(lanes[1]), "unequal timing panels")
    se = math.sqrt(math.fsum(variance(b, lag) for b in lanes)) / (2 * n)
    a, b = map(mean, lanes)
    avg = (a + b) / 2
    lo = avg - critical(n - 1) * se
    return [
        control,
        multiplier,
        lag,
        n,
        a,
        b,
        avg,
        se,
        lo if se else "-",
        int(se > 0 and min(a, b, lo) > 0),
    ]


def calibration(group, label):
    bins = {"all": []}
    for p in group:
        d = p.arms["w4"]
        for i, w in enumerate(d.widths):
            if not w:
                continue
            m = p.rows[i]
            q = p.labels[label][i]
            base = q[m.order[0]]
            values = m.score / 1e6, q[d.proposals[i]] - base, q[d.actions[i]] - base
            bins.setdefault(m.n, []).append(values)
            bins["all"].append(values)
    for n, items in bins.items():
        score, gross, net = zip(*items, strict=True)
        tried = sum(g != 0 for g in gross)
        accepted = sum(g != 0 for g in net)
        yield [
            n,
            len(items),
            mean(score),
            mean(gross),
            mean(net),
            tried,
            accepted,
            rate(tried - accepted, tried),
        ]


def drift(pools, name):
    declines = []
    for p in pools:
        declines.append(
            [
                x - y
                for x, y in zip(
                    rewards(p, name, "stable"), rewards(p, name, "drift"), strict=True
                )
            ]
        )
    return [
        mean(map(mean, declines)),
        sum(x > 0.5 for d in declines for x in d),
        sum(max(d) > 0.5 for d in declines),
        max(map(max, declines)),
    ]


def outcomes(pools, cell, fixed, tables):
    timings = {}
    for control in (*FIXED, "nominal", "gain"):
        for scale in (1.0, 1.02):
            for lag in (0, 4, 16):
                t = timing(pools, control, scale, lag)
                timings[control, scale, lag] = t
                tables["timing"].append([*cell, *t])
    clock = timings[fixed, 1.02, 4][-1]
    unstable = int(clock != timings[fixed, 1.02, 16][-1])
    closest = min(FIXED, key=lambda m: abs(timings[m, 1.0, 4][6]))
    before = {}
    for label in LABELS:
        prefix = [*cell, label]
        for row in calibration(pools, label):
            tables["calibration"].append([*prefix, *row])
        pairs = {}
        for name in METHODS:
            if name == "zero":
                continue
            for ctrl in METHODS:
                if ctrl == name or not (
                    name == "count"
                    or ctrl == "zero"
                    or (name == "gain" and ctrl == fixed)
                ):
                    continue
                row, deltas, losses, changed = contrast(pools, label, name, ctrl)
                tables["paired"].append([*prefix, *row])
                pairs[name, ctrl] = (deltas, losses, changed)
                if name == "count" and ctrl in ("zero", fixed):
                    if label == "stable":
                        before[ctrl] = losses
                    else:
                        a, b = before[ctrl], losses
                        tables["transfer"].append(
                            [
                                *cell,
                                ctrl,
                                sum(a),
                                sum(b),
                                sum(x and not y for x, y in zip(a, b, strict=True)),
                                sum(y and not x for x, y in zip(a, b, strict=True)),
                            ]
                        )
        c = pairs["count", fixed][0]
        g = pairs["gain", fixed][0]
        tests = {}
        for ctrl in (*FIXED, "zero"):
            tests["count-" + ctrl] = mean_gate(pairs["count", ctrl][0])
        tests["gain-fixed"] = mean_gate(g)
        tests["retention"] = mean_gate([x - 0.9 * y for x, y in zip(c, g, strict=True)])
        if cell[0] == "overlap":
            tests["count-nominal"] = mean_gate(pairs["count", "nominal"][0])
        for peer in ("zero", fixed):
            _, bad, changes = pairs["count", peer]
            tests["risk-" + peer] = risk_gate(bad, [True] * len(pools))
            tests["conditional-" + peer] = risk_gate(bad, changes)
        for name, stats in tests.items():
            tables["tests"].append([*prefix, name, *stats])
        passed = all(x[-1] for x in tests.values())
        tables["summary"].append(
            [
                *prefix,
                fixed,
                closest,
                mean(c),
                mean(g),
                mean(c) / mean(g) if mean(g) > 0 else "-",
                int(passed),
                clock,
                unstable,
                int(passed and clock and not unstable),
            ]
        )


def collection(cells):
    common = cells["independent", 16]
    n = len(common)
    observations = sum(32 * (m.n + 16) for p in common for m in p.rows)
    runs = [r for pools in cells.values() for p in pools for r in p.arms.values()]
    return [
        n,
        observations,
        len(runs),
        8 * len(runs),
        2 * sum(sum(r.widths) for r in runs),
        sum(p.draw_ns for p in common) / 1e6,
        sum(r.times[0] for r in runs) / 1e6,
        *(ns / 1e6 for ns in common[0].table_ns),
    ]


def placement(pools):
    bins = {}
    for p in pools:
        for i, m in enumerate(p.rows):
            selected = [
                int(p.arms[name].widths[i] > 0)
                for name in ("nominal", "count", "gain", "w4")
            ]
            bins.setdefault((m.nominal, m.n), []).append(
                [1, *selected, int(selected[0] != selected[1])]
            )
    for key, values in sorted(bins.items()):
        yield [*key, *map(sum, zip(*values, strict=True))]


HEADERS = {
    "collection": "panel pools generated_draws batches initial_rows recurrent_rows generation_ms decision_ms risk_table_ms gain_table_ms",
    "placement": "condition B nominal N menus nominal_searched count_searched gain_searched fixed4_searched count_nominal_changes",
    "costs": "panel condition B method pools forecast_draws payment_draws initial_rows visits recurrent_rows skipped total_us table_us decision_us fit_us schedule_us play_us guard_us release_us predicted_risk",
    "quality": "panel condition B method label pools return regret covered hits bad_menus bad_pools worst_regret",
    "drift": "condition B method mean_drop severe_menus severe_pools largest_drop",
    "paired": "condition B label method peer pools delta low95 high95 changed_plans new_searches changed_pools changed_menus wins losses severe_losses large_wins severe_pools better_pools severe_rate conditional_rate worst_loss panel index menu choice baseline",
    "transfer": "condition B peer stable_severe drift_severe only_stable only_drift",
    "calibration": "condition B label N menus estimate gross net proposals accepted rejection_rate",
    "timing": "condition B peer factor lag blocks_per_panel a_us b_us pooled_us se_us lower_us pass",
    "tests": "condition B label component denominator estimate bound panel_a panel_b pass",
    "summary": "condition B label fixed nearest count_delta gain_delta fraction quality_pass time_pass unstable recommend",
}


def summaries(panels, selected):
    tables = {name: [] for name in HEADERS}
    panels[BOTH] = {
        cell: panels[BLIND[0]][cell] + panels[BLIND[1]][cell] for cell in selected
    }
    for panel, cells in panels.items():
        if panel != BOTH:
            tables["collection"].append([panel, *collection(cells)])
        for cell, pools in cells.items():
            for name in METHODS:
                prefix = [panel, *cell, name]
                tables["costs"].append([*prefix, *costs(pools, name)])
                for label in LABELS:
                    tables["quality"].append(
                        [*prefix, label, *quality(pools, name, label)]
                    )
                if panel == BOTH:
                    tables["drift"].append([*cell, name, *drift(pools, name)])
            if panel == BOTH:
                tables["placement"].extend([*cell, *row] for row in placement(pools))
                outcomes(pools, cell, selected[cell], tables)
    return {name + ".tsv": render(HEADERS[name], rows) for name, rows in tables.items()}
