"""Select the neural control without screening labels. Evaluate paired log histories."""

import math
import statistics as st

from packets import keys_for, split
from tables import population
from world import (
    BUDGETS,
    FULL,
    GAP,
    PANEL,
    evaluate,
    expanded,
    require,
    sequence,
    support,
    validation,
)

ALPHA = 0.05 / 17
SEVERE = 0.025
MARGIN = 0.0005
PRIMARY = "EFLNB"


def calibrate(task, records, labels, stats):
    require(len(records) == len(labels) == PANEL["development"], "development size")
    selected = {}
    for n in BUDGETS:
        scores = {
            key: st.fmean(
                validation(observations, expanded(r.scores[n, False, key].values))
                for observations, r in zip(labels, records, strict=True)
            )
            for key in keys_for(0, False, None)
        }
        top = max(scores.values())
        best = min((k for k, v in scores.items() if v >= top - 1e-10), key=split)
        selected[n] = best
        for k, v in scores.items():
            code, steps, read = split(k)
            stats["selection"].append(
                (task, n, k, *sequence(code), steps, read, v, int(k == best))
            )
    return selected


def upper(k, n):
    require(0 <= k <= n and n > 0, "event count")
    if k == n:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(60):
        p = (low + high) / 2
        if (
            math.fsum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
            > ALPHA
        ):
            low = p
        else:
            high = p
    return high


def summarize(xs):
    se = st.stdev(xs) / math.sqrt(len(xs))
    return st.fmean(xs), se


def direction(d, margin):
    mean, se = summarize(d)
    lower = mean - 3 * se
    changed = mean - (max(d) + SEVERE) / len(d)
    return lower, changed, int(se > 1e-12 and min(lower, changed) > margin)


def risk(deltas):
    pairs = list(zip(*deltas, strict=True))
    severe = sum(min(row) <= -SEVERE for row in pairs)
    reverse = sum(max(row) >= SEVERE for row in pairs)
    return severe, reverse, upper(severe, len(pairs))


def coverage():
    for mode in ("complete", "alias", "gap"):
        direct, pooled, band = support(mode)
        for n in BUDGETS:
            for key in FULL + "J":
                status = "observed"
                if mode == "gap":
                    status = "extrapolated" if key in GAP else "undefined"
                elif key == "J":
                    status = "gap_only"
                elif key == "D" and direct < 98:
                    status = "undefined"
                yield (
                    mode,
                    n,
                    band * n,
                    (56 - band) * n,
                    direct,
                    98,
                    pooled,
                    28,
                    band,
                    56,
                    key,
                    status,
                )


def diagnostics(task, records, stats):
    tables = {method: population(task, method) for method in "XBTL"}
    optimal = expanded(tables["T"])
    payoff = {
        m: evaluate(task, expanded(plan), optimal)[0] for m, plan in tables.items()
    }
    for n in BUDGETS:

        def error(r, n=n):
            a, b = r.scores[n, False, "W"].values, tables["B"]
            return st.fmean(x - y for x, y in zip(a, b, strict=True))

        value = st.fmean(r.scores[n, False, "W"].reward for r in records)
        bias, se = summarize([error(r) for r in records])
        stats["population"].append(
            (
                task,
                n,
                payoff["T"],
                payoff["X"],
                payoff["B"],
                payoff["L"],
                payoff["T"] - payoff["B"],
                payoff["B"] - value,
                bias,
                se,
            )
        )


def method(task, records, n, gap, key, stats):
    items = [r.scores[n, gap, key] for r in records]
    scores = [v.reward for v in items]
    regrets = [
        r.scores[0, False, "O"].reward - v for r, v in zip(records, scores, strict=True)
    ]
    mismatch = st.fmean(x.error for x in items)
    stats["policies"].append(
        (
            task,
            n,
            int(gap),
            key,
            *summarize(scores),
            st.fmean(regrets),
            max(regrets),
            mismatch,
            mismatch * 8 / 7,
            min(scores),
            sum(g >= SEVERE for g in regrets),
        )
    )
    chosen = items[0].key
    steps = split(chosen)[1] if key == "N" else 0
    forward = 0
    if key == "N":
        _, period, _ = sequence(split(chosen)[0])
        refreshes = 0 if period == 1 else 1 + steps // period
        forward = 56 * (steps + refreshes + 1)
    calls = n * (42 if gap else 56)
    reads = calls * (steps or 1)
    # Structural integrations do 56 one-band integrals. E applies one bid four times.
    evaluations = 56 if key in "XBTLO" else reads * (4 if key == "E" else 1)
    spans = [
        (r.buffer[n, gap] if n else 0, v.fit, v.mean, v.export, v.total(), v.query)
        for r, v in zip(records, items, strict=True)
    ]
    times = [st.median(col) for col in zip(*spans, strict=True)]
    stats["costs"].append(
        (
            task,
            n,
            int(gap),
            chosen,
            calls,
            reads,
            evaluations,
            forward,
            steps,
            448 * n,
            8 * len(items[0].values),
            *times,
            st.fmean(x.clips for x in items) / 56,
        )
    )
    return scores


def contrasts(task, records, n, gap, stats):
    scores = {
        k: method(task, records, n, gap, k, stats) for k in (GAP if gap else FULL)
    }
    a = "J" if gap else "W"
    reverse = {("external", 32): "E", ("strong", 32): "F"}
    deltas = {}
    criteria = []
    for b in scores:
        if b == a:
            continue
        x, y = a, b
        margin = None
        if not gap:
            if task == "feedback" and b in PRIMARY:
                margin = MARGIN if b == "E" else -MARGIN
            elif reverse.get((task, n)) == b:
                x, y = b, a
                margin = MARGIN if x == "F" else -MARGIN
        d = [s - t for s, t in zip(scores[x], scores[y], strict=True)]
        deltas[(x, y)] = d
        lower, changed, passed = direction(d, margin or 0.0)
        if margin is not None:
            criteria.append(passed)
        wins = sum(z > 1e-10 for z in d)
        losses = sum(z < -1e-10 for z in d)
        stats["contrasts"].append(
            (
                task,
                n,
                int(gap),
                x,
                y,
                len(d),
                *summarize(d),
                lower,
                changed,
                wins,
                len(d) - wins - losses,
                losses,
                min(d),
                max(d),
                sum(z <= -SEVERE for z in d),
                sum(z >= SEVERE for z in d),
                margin if margin is not None else "-",
                passed if margin is not None else "-",
            )
        )
    return deltas, criteria


def screen(task, records, plan, stats):
    require(
        len(records) == PANEL["screen"] and set(plan) == set(BUDGETS), "screen sample"
    )
    diagnostics(task, records, stats)
    method(task, records, 0, False, "O", stats)
    margins = []
    ratios = []
    d = {}
    for n in BUDGETS:
        for gap in (False, True):
            diffs, checks = contrasts(task, records, n, gap, stats)
            margins.extend(checks)
            if gap:
                continue
            for (x, y), values in diffs.items():
                key = y if x == "W" else x
                d.setdefault(key, []).append(
                    values if x == "W" else [-v for v in values]
                )
        ratios.append(
            st.median(
                (r.buffer[n, False] + r.scores[n, False, "W"].total())
                / (r.buffer[n, False] + r.scores[n, False, "N"].total())
                for r in records
            )
        )
    risks = []
    for key, values in d.items():
        k, opposite, bound = risk(values)
        primary = task == "feedback" and key in PRIMARY
        if primary:
            risks.append(int(bound < 0.05))
        stats["risks"].append(
            (task, "W", key, len(records), k, opposite, bound, int(primary))
        )
    require(
        len(margins) == {"external": 1, "feedback": 10, "weak": 0, "strong": 1}[task],
        "primary count",
    )
    require(len(risks) == (5 if task == "feedback" else 0), "risk count")
    stats["decision"].append(
        (
            task,
            sum(margins),
            len(margins),
            sum(risks),
            len(risks),
            *ratios,
            int(max(ratios) < 0.5) if task == "feedback" else "-",
        )
    )


def verdict(rows):
    means = sum(x[1] for x in rows)
    risks = sum(x[3] for x in rows)
    passed = next(x[-1] for x in rows if x[0] == "feedback")
    return (
        "joint",
        means,
        12,
        risks,
        5,
        "-",
        "-",
        int(means == 12 and risks == 5 and passed),
    )
