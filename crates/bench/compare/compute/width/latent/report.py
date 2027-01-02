"""Compare placements and estimate risk on independent pools of menus."""

import math
import statistics
from collections import defaultdict
from functools import cache
from itertools import combinations

from observe import BLIND, CELLS, FIXED, METHODS, equal_probability, previous, require

ALPHA = 0.05 / 80
CRITICAL = statistics.NormalDist().inv_cdf(1 - ALPHA)
mean = statistics.fmean
select = previous.select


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


@cache
def critical(df):
    lo, hi = 0.0, 8.0
    for _ in range(55):
        m = (lo + hi) / 2
        if previous.probability(m, df) > 2 * ALPHA:
            lo = m
        else:
            hi = m
    return hi


def timing(group, peer, scale, lag):
    parts = {key: [] for key in BLIND}
    for p in group:
        # Apply the margin before adding a table cost to each deployment.
        fixed = scale * p.arms[peer].times[0] + previous.amortized(p, peer)
        test = p.arms["moment"].times[0] + previous.amortized(p, "moment")
        parts[p.panel].append((fixed - test) / 1000)
    blocks = []
    for values in parts.values():
        require(len(values) % 24 == 0 and len(values) > 24, "incomplete time block")
        blocks.append([mean(values[i : i + 24]) for i in range(0, len(values), 24)])
    n = len(blocks[0])
    require(n == len(blocks[1]), "unbalanced clock panels")
    a, b = map(mean, blocks)
    estimate = (a + b) / 2
    se = math.sqrt(sum(previous.variance(v, lag) for v in blocks)) / (2 * n)
    lower = estimate - critical(n - 1) * se
    return [
        peer,
        scale,
        lag,
        n,
        a,
        b,
        estimate,
        se,
        lower if se else "-",
        int(se > 0 and min(a, b, lower) > 0),
    ]


def equal_curve(n, r):
    return math.fsum(
        math.comb(n - 1, j)
        * r**j
        * (1 - r) ** (n - 1 - j)
        * float(equal_probability(n - j))
        for j in range(n)
    )


@cache
def curve_rho(n, matches):
    # For calibration only, invert the expected match rate under the uniform prior.
    lo, hi = 0.0, 1.0
    for _ in range(54):
        mid = (lo + hi) / 2
        if equal_curve(n, mid) < matches / 32:
            lo = mid
        else:
            hi = mid
    return (n - 1) * (lo + hi) / (2 * n)


def calibration(group):
    levels = defaultdict(list)
    for p in group:
        for row, x in zip(p.rows, p.audit, strict=True):
            n = row.n // 2
            levels["all", "all", "all"].append((row, x))
            levels[n, int(x.high), int(x.shifted)].append((row, x))
    for key, items in levels.items():
        actual = [x.rho for _, x in items]
        stats = []
        for arm in ("moment", "raw", "eqsize", "ids", "curve"):
            estimates = [
                x.duplicates / (16 * r.n)
                if arm == "ids"
                else curve_rho(r.n // 2, r.matches)
                if arm == "curve"
                else float(r.n / getattr(r, arm) - 1)
                for r, x in items
            ]
            delta = [u - v for u, v in zip(estimates, actual, strict=True)]
            stats.extend(
                [
                    mean(estimates),
                    mean(map(abs, delta)),
                    math.sqrt(mean(d * d for d in delta)),
                ]
            )
        zero = sum(r.v == 0 for r, _ in items)
        low = sum(r.v > 0 and (r.n // 2 - 1) * (r.n // 2) * r.d < r.v for r, _ in items)
        high = sum(r.v > 0 and (r.n // 2 - 1) * r.d > r.v for r, _ in items)
        equal = sum(r.matches == 32 for r, _ in items)
        raw_low = sum(3 * r.d < 32 for r, _ in items)
        raw_high = sum(3 * r.d > 16 * r.n for r, _ in items)
        eq_low = sum(r.matches < 32 * equal_probability(r.n // 2) for r, _ in items)
        eq_high = sum(3 * r.matches > 64 for r, _ in items)
        yield [
            *key,
            len(items),
            zero,
            low,
            high,
            raw_low,
            raw_high,
            eq_low,
            eq_high,
            equal,
            mean(actual),
            *stats,
        ]


def diagnostics(group, reference):
    stats = []
    for p in group:
        n = reverse = detected = corrected = 0
        for i, j in combinations(range(8), 2):
            a, b = p.rows[i], p.rows[j]
            if a.n == b.n:
                continue
            n += 1
            truth = a.n / (1 + p.audit[i].rho) - b.n / (1 + p.audit[j].rho)
            swapped = (a.n - b.n) * truth < 0
            changed = (a.n - b.n) * (a.moment - b.moment) < 0
            reverse += swapped
            detected += changed
            corrected += swapped and changed
        stats.append((n, reverse, detected, corrected))
    for event in ("none", "match", "zero"):
        skip = [
            event != "none"
            and any((r.matches == 32 if event == "match" else r.v == 0) for r in p.rows)
            for p in group
        ]
        pairs = [
            sum(row[j] for row, x in zip(stats, skip, strict=True) if not x)
            for j in range(4)
        ]
        deltas = [
            mean(y for y, x in zip(reference[name][0], skip, strict=True) if not x)
            if not all(skip)
            else "-"
            for name in ("nominal", "eqsize", "w4")
        ]
        yield [event, len(skip) - sum(skip), sum(skip), *deltas, *pairs]


def quality(group, name):
    gross = []
    proposals = kept = bad = 0
    for p in group:
        worst = 0.0
        run = p.arms[name]
        for m, q, i, j in zip(
            p.rows, p.labels["stable"], run.proposals, run.actions, strict=True
        ):
            base = m.order[0]
            proposals += i != base
            kept += j != base
            gross.append(q[i])
            worst = max(worst, q[base] - q[i])
        bad += worst > 0.5
    return [*previous.quality(group, name, "stable"), mean(gross), proposals, kept, bad]


def comparisons(tables, group, cell, fixed):
    # Keep the same denominator for proposed and protected choices within each pool.
    focus = {}
    cheap = None
    for name in METHODS[1:]:
        for peer in METHODS:
            if name == peer:
                continue
            if (
                name != "moment"
                and peer != "zero"
                and not (name == "eqsize" and peer in ("nominal", "equal", "w4", fixed))
                and (name, peer) != ("scaled", "proxy")
            ):
                continue
            row, deltas, losses, changes = previous.contrast(
                group, "stable", name, peer
            )
            tables["paired"].append([*cell, *row])
            if name == "moment":
                focus[peer] = (deltas, losses, changes)
            if name == "eqsize" and peer == "nominal":
                cheap = deltas
    require(cheap is not None, "missing comparison")
    tests = {}
    for peer in (*FIXED, "zero", "nominal", "eqsize", "raw", "proxy"):
        tests["moment-" + peer] = mean_gate(focus[peer][0])
    tests["eqsize-nominal"] = mean_gate(cheap)
    tests["retention"] = mean_gate(
        [x - 0.9 * y for x, y in zip(cheap, focus["nominal"][0], strict=True)]
    )
    assumed = all(
        tests["moment-" + p][-1]
        for p in (*FIXED, "zero", "nominal", "eqsize", "raw", "proxy")
    )
    simple = tests["eqsize-nominal"][-1]
    retained = simple and tests["moment-nominal"][-1] and tests["retention"][-1]
    risks = {}
    for peer in ("zero", *FIXED):
        _, bad, changed = focus[peer]
        tests["risk-" + peer] = risk_gate(bad, [True] * len(group))
        tests["conditional-" + peer] = risk_gate(bad, changed)
        risks[peer] = tests["risk-" + peer][-1] and tests["conditional-" + peer][-1]
    for label, stats in tests.items():
        auxiliary = label.startswith(("risk-", "conditional-")) and label.split("-")[
            1
        ] not in ("zero", "w4", fixed)
        insufficient = label.startswith("conditional-") and (
            stats[0] < 144 or "-" in stats[3:5]
        )
        tables["tests"].append(
            [*cell, label, int(auxiliary), int(insufficient), *stats]
        )
    clock = {}
    for peer in (*FIXED, "zero", "eqsize", "proxy", "scaled", "raw"):
        for scale in (1.0, 1.02) if peer in FIXED else (1.0,):
            for lag in (0, 4, 16):
                t = timing(group, peer, scale, lag)
                tables["timing"].append([*cell, *t])
                if scale > 1:
                    clock[peer, lag] = t[-1]
    passed = clock[fixed, 4] and clock["w4", 4]
    unstable = any(clock[r, 4] != clock[r, 16] for r in (fixed, "w4"))
    replace = (
        assumed
        and risks["zero"]
        and risks[fixed]
        and risks["w4"]
        and passed
        and not unstable
    )
    d = mean(focus["nominal"][0])
    tables["summary"].append(
        [
            *cell,
            fixed,
            d,
            mean(cheap),
            mean(cheap) / d if d > 0 else "-",
            int(assumed),
            simple,
            retained,
            risks["zero"],
            risks[fixed],
            risks["w4"],
            passed,
            int(unstable),
            int(replace),
        ]
    )
    tables["sensitivity"].extend([*cell, *r] for r in diagnostics(group, focus))


def collection(cells):
    group = cells["low", 16]
    # One low copy probability per menu. Each offer needs three rate draws, 2n forecast draws, n-1 copy draws, and sixteen payments.
    uniforms = sum(1 + 32 * (3 * (m.n // 2) + 18) for p in group for m in p.rows)
    decisions = [d for pools in cells.values() for p in pools for d in p.arms.values()]
    return [
        len(group),
        uniforms,
        8 * len(group) * 5,
        len(decisions),
        8 * len(decisions),
        2 * sum(sum(d.widths) for d in decisions),
        sum(p.draw_ns for p in group) / 1e6,
        sum(d.times[0] for d in decisions) / 1e6,
        group[0].table_ns[0] / 1e6,
    ]


HEADERS = {
    "collection": "panel pools uniform_draws menu_keys batches initial_rows recurrent_rows generation_ms decision_ms table_ms",
    "calibration": "view n high beta menus V_zero clipped_low clipped_high raw_low raw_high eq_low eq_high all_equal true_rho moment moment_mae moment_rmse raw raw_mae raw_rmse eqsize eqsize_mae eqsize_rmse ids ids_mae ids_rmse curve curve_mae curve_rmse",
    "costs": "panel view B method distinct_forecast_draws "
    + previous.HEADERS["costs"]
    .split("method ")[1]
    .replace("forecast_draws", "nominal_forecast_draws"),
    "quality": "panel view B method pools return regret covered hits bad_menus bad_pools worst_regret gross_return proposals accepted gross_severe_zero_pools",
    "paired": "view B " + previous.HEADERS["paired"].split("label ")[1],
    "timing": previous.HEADERS["timing"].replace("condition", "view"),
    "tests": "view B component descriptive insufficient denominator estimate bound panel_a panel_b pass",
    "summary": "view B fixed moment_delta eqsize_delta fraction extra_pass equality_gain retained zero_safe fixed_safe w4_safe time_pass unstable recommend",
    "sensitivity": "view B drop retained_pools dropped_pools over_nominal over_eqsize over_w4 unequal_n_pairs true_reversals estimated_reversals correct_reversals",
}


def summaries(panels, selected):
    tables = {k: [] for k in HEADERS}
    panels["both"] = {c: panels[BLIND[0]][c] + panels[BLIND[1]][c] for c in CELLS}
    for panel, cells in panels.items():
        if panel != "both":
            tables["collection"].append([panel, *collection(cells)])
        for cell, group in cells.items():
            view, budget = cell
            unique = sum(
                32 * m.n - x.duplicates
                for p in group
                for m, x in zip(p.rows, p.audit, strict=True)
            )
            for name in METHODS if panel not in ("dev", "validation") else METHODS[:4]:
                tables["costs"].append(
                    [panel, *cell, name, unique, *previous.costs(group, name)]
                )
                tables["quality"].append([panel, *cell, name, *quality(group, name)])
            if panel == "both":
                if budget == 16:
                    tables["calibration"].extend([view, *r] for r in calibration(group))
                comparisons(tables, group, cell, selected["low", budget])
    return {k + ".tsv": previous.render(HEADERS[k], rows) for k, rows in tables.items()}
