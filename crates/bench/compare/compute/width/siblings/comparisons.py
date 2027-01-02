"""Paired comparisons use one independent observation per start."""

import math
from dataclasses import dataclass
from fractions import Fraction
from statistics import fmean, median, stdev

from panel import CASES, CONTRASTS, FIXED, LEGACY, require, study, t_limit, table


def choose(groups):
    """Resolve exact ties in the registered method order."""
    picked = {}
    result = [["task", "prior", "method", "starts", "loss", "regret"]]
    for task, group in groups.items():
        for p in (0, 1):
            scores = {}
            for method in FIXED:
                costs = [
                    sum(x.loss(c, method) for c in CASES if c[0] == p) for x in group
                ]
                scores[method] = (
                    sum(
                        Fraction(
                            c, max(1, max(u.labels.values()) - min(u.labels.values()))
                        )
                        for u, c in zip(group, costs, strict=True)
                    ),
                    sum(costs),
                )
            winner = min(FIXED, key=lambda name: scores[name][0])
            picked[task, p] = winner
            total, loss = scores[winner]
            result.append(
                (task, p, winner, len(group), loss, float(total / (4 * len(group))))
            )
    return picked, table(result)


def upper(k, n):
    """Invert the binomial CDF for a one-sided upper limit."""
    require(0 <= k <= n and n > 0, "risk denominator")
    if k == n:
        return 1.0
    terms = [math.comb(n, i) for i in range(k + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        prob = math.fsum(c * p**i * (1 - p) ** (n - i) for i, c in enumerate(terms))
        if prob > 0.05 / 18:
            lo = p
        else:
            hi = p
    return hi


def ratio(x, y):
    return x / y if y else "-"


def mean(seq):
    return fmean(seq) if seq else "-"


@dataclass
class Pair:
    normalized: float
    raw: float
    se: float
    adverse: set
    safe: bool
    cost: bool


def contrast(out, stage, task, group, left, right, tuned, scope="all", cells=CASES):
    threshold = study.SEVERE[task]
    raw = []
    normalized = []
    equal = []
    equal_menus = 0
    times = []
    adverse = set()
    up = down = changes = positive = negative = improved = lost = 0
    steps_a = steps_b = rows_a = rows_b = time_a = time_b = 0
    for i, sample in enumerate(group):
        best = max(sample.labels.values())
        span = max(1, best - min(sample.labels.values()))
        gains = []
        matching = []
        for c in cells:
            baseline = tuned[task, c[0]] if right == "Tuned" else right
            a = sample.plays[*c, left]
            b = sample.plays[*c, baseline]
            u, v = sample.labels[a.action], sample.labels[b.action]
            delta = u - v
            raw.append(delta)
            gains.append(delta / span)
            changes += a.action != b.action
            positive += delta > 0
            negative += delta < 0
            improved += u == best and v < best
            lost += v == best and u < best
            up += delta >= threshold
            if delta <= -threshold:
                down += 1
                adverse.add(i)
            rows_a += a.rows
            rows_b += b.rows
            steps_a += a.moves
            steps_b += b.moves
            time_a += a.ns
            time_b += b.ns
            times.append(a.ns / b.ns)
            if a.rows == b.rows:
                matching.append(delta / span)
        if matching:
            equal.append(fmean(matching))
            equal_menus += len(matching)
        normalized.append(fmean(gains))
    se = stdev(normalized) / math.sqrt(len(group)) if len(group) > 1 else 0.0
    out["pairs"].append(
        (
            stage,
            task,
            scope,
            left,
            right,
            len(group),
            len(raw),
            fmean(normalized),
            fmean(raw),
            se,
            changes,
            positive,
            negative,
            improved,
            lost,
            up,
            down,
            len(adverse),
            ratio(down, changes),
            min(raw),
            max(raw),
            equal_menus,
            len(equal),
            mean(equal),
            ratio(rows_a, rows_b),
            ratio(steps_a, steps_b),
            ratio(time_a, time_b),
            median(times),
        )
    )
    return Pair(
        fmean(normalized),
        fmean(raw),
        se,
        adverse,
        down <= up,
        rows_a <= rows_b and steps_a <= steps_b and time_a <= time_b,
    )


def assess(out, stage, task, group, tuned):
    comparisons = {}

    def pair(x, y, scope="all", cells=CASES):
        key = (x, y, scope)
        if key not in comparisons:
            comparisons[key] = contrast(
                out, stage, task, group, x, y, tuned, scope, cells
            )
        return comparisons[key]

    pair("A16", "T16")
    for family in "TW":
        pair("S" + family + "16", "I" + family + "16")
        pair("BS" + family + "16", "BI" + family + "16")
    result = {}
    for left, right in CONTRASTS:
        main = pair(left, right)
        capped = pair(
            "c" + left, "c" + right, "rows", [c for c in CASES if c[2] == 128]
        )
        if task == "J":
            pair(left, right, "rounds", [(p, v, b - 8) for p, v, b in CASES])
        if task == "G":
            for b in (32, 128):
                for label, full in [("full", True), ("partial", False)]:
                    items = [s for s in group if (b % len(s.labels) == 0) == full]
                    if items:
                        contrast(
                            out,
                            stage,
                            task,
                            items,
                            left,
                            right,
                            tuned,
                            label + str(b),
                            [c for c in CASES if c[2] == b],
                        )
        budgets = [
            pair(left, right, str(b), [c for c in CASES if c[2] == b]).normalized
            for b in (32, 128)
        ]
        matched = (pair(left, "M16"), pair(left, "Tuned"), pair(left, "Z"))
        pair(left, LEGACY[task])
        pair(left, "W4")
        use = True
        bad = set(main.adverse)
        for p in (0, 1):
            rolls = [c for c in CASES if c[0] == p]
            refs = ["T16", "M16", "Tuned", "Z"]
            if task == "J" and p == 1:
                refs.append("F")
            for ref in refs:
                other = pair(left, ref, "p" + str(p), rolls)
                bad.update(other.adverse)
                use &= other.raw > 0 and other.normalized > 0 and other.safe
        base, fixed, zero = matched
        screen = (
            main.normalized > 0
            and base.normalized > 0
            and min(fixed.normalized, zero.normalized) >= 0
            and main.safe
        )
        result[left] = (
            main,
            screen,
            min(budgets) >= 0,
            capped.normalized >= 0,
            use and main.safe and fixed.cost,
            len(bad),
        )
    return result


def qualify(out, effects):
    qualified = {}
    for t, values in effects["dev"].items():
        for left, (dev, *_) in values.items():
            val, screen, *_ = effects["validation"][t][left]
            passed = dev.normalized > 0 and screen
            qualified[t, left] = passed
            out["screen"].append(
                (
                    t,
                    left,
                    dev.normalized,
                    val.normalized,
                    int(dev.normalized > 0),
                    int(screen),
                    int(passed),
                )
            )
    return qualified


def confirm(out, effects, qualified):
    multiplier = t_limit(255, 18)
    for (task, left), ok in qualified.items():
        main, _, budgets, cap, use, harm = effects["blind"][task][left]
        lo = main.normalized - main.se * multiplier
        hi = main.normalized + main.se * multiplier
        risk = upper(harm, 256)
        both = all(effects[p][task][left][0].normalized > 0 for p in "ab")
        mechanism = (
            ok and main.se > 0 and lo > 0 and both and cap and budgets and main.safe
        )
        out["confirm"].append(
            (
                task,
                left,
                main.normalized,
                lo,
                hi,
                int(both),
                int(budgets),
                int(cap),
                int(main.safe),
                harm,
                risk,
                int(mechanism),
                int(mechanism and use and risk <= 0.05),
            )
        )
