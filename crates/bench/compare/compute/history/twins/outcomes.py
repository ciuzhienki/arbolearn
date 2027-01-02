"""Joint inference uses the sampled law as the unit, with one indicator per direction."""

import math
import statistics as st
from collections import Counter
from functools import cache

import worlds as w
from values import describe
from worlds import BUDGETS, FAMILIES, MASKS, PANELS, RULES, SIGNS, require, text

PRIMARY = tuple(("S", a) for a in ("K", "X", "P")) + tuple(
    ("I", a) for a in ("A", "S", "H", "K", "P", "O")
)
DESCRIPTIVE = (("A", "S"), ("I", "J"), ("S", "U"), ("S", "F"), ("I", "U"), ("I", "F"))
CELLS = len(BUDGETS) * len(MASKS) * len(FAMILIES)
FAMILY = len(PRIMARY) * CELLS
N = PANELS["a"] + PANELS["b"]
TAIL = 0.02 / (2 * FAMILY)
Z = st.NormalDist().inv_cdf(1 - TAIL)
MARGIN = 0.0005
SEVERE = 0.025
ALPHA = 0.01 / (2 * CELLS)
IDENT = ("task", "visible", "budget")


@cache
def upper(k, n=N):
    require(0 <= k <= n, "invalid count")
    if k == n:
        return 1.0
    a, b = k / n, 1.0
    logc = math.log(math.comb(n, k))
    for _ in range(55):
        p = (a + b) / 2
        if p == 1:
            return 1.0
        total = term = 1.0
        for j in range(k, 0, -1):
            term *= j * (1 - p) / (p * (n - j + 1))
            total += term
            if term < 1e-18:
                break
        if logc + k * math.log(p) + (n - k) * math.log1p(-p) + math.log(
            total
        ) > math.log(TAIL):
            a = p
        else:
            b = p
    return b


@cache
def order(n=N, tail=TAIL):
    # Number of observations to trim on each side for a central median interval.
    total = 0
    for k in range(n):
        total += math.comb(n, k)
        if total / (1 << n) > tail:
            require(k > 0, "too few observations for a finite median interval")
            return k - 1
    raise ValueError("bad median rank")


def gate(lo, hi, a, b, risk, reverse):
    if lo == hi:
        return "zero_variance"
    if lo > MARGIN and min(a, b) > 0:
        return "gain" if risk < 0.01 else "forward_risk"
    if hi < -MARGIN and max(a, b) < 0:
        return "loss" if reverse < 0.01 else "reverse_risk"
    if lo > -MARGIN and hi < MARGIN:
        return "parity" if max(risk, reverse) < 0.01 else "risk"
    return "no_useful_gain" if hi < MARGIN else "open"


def diff(row, a, b):
    changes = tuple(d[a][0] - d[b][0] for d in row.values)
    return tuple(0.0 if abs(x) <= 1e-10 else x for x in changes)


def summarize(key, rows, pair):
    first, second = pair
    changes = [diff(row, first, second) for row in rows]
    means = [(a + b) / 2 for a, b in changes]
    require(len(means) == N and all(map(math.isfinite, means)), "missing law")
    worse = [min(x) for x in changes]
    better = [max(x) for x in changes]
    severe = sum(d <= -SEVERE for d in worse)
    reverse = sum(d >= SEVERE for d in better)
    a, b = st.fmean(means[: N // 2]), st.fmean(means[N // 2 :])
    mean = st.fmean(means)
    radius = Z * st.stdev(means) / math.sqrt(N)
    lo, hi = mean - radius, mean + radius
    risk, back = upper(severe), upper(reverse)
    ordered = sorted(means)
    formal = pair in PRIMARY
    row = (
        *key,
        *pair,
        N,
        mean,
        a,
        b,
        *(
            (
                lo,
                hi,
                st.median(ordered),
                ordered[order()],
                ordered[-1 - order()],
                risk,
                back,
                int(risk >= 0.01),
                int(back >= 0.01),
                gate(lo, hi, a, b, risk, back),
            )
            if formal
            else ("", "", st.median(ordered), "", "", "", "", "", "", "descriptive")
        ),
    )
    minimum = min(worse)
    pos = worse.index(minimum)
    panel, index = divmod(pos, N // 2)
    tail = (
        *key,
        *pair,
        severe,
        reverse,
        sum(x <= -SEVERE and y >= SEVERE for x, y in zip(worse, better, strict=True)),
        *(sum(row[j] <= -SEVERE for row in changes) for j in range(2)),
        minimum,
        w.BLIND[panel],
        index,
        SIGNS[changes[pos].index(minimum)],
        st.fmean(sorted(worse)[:103]),
        max(better),
    )
    return row, tail


def harm(key, rows, second):
    def bad(row, method):
        return min(diff(row, method, "P")) <= -SEVERE

    flags = [(bad(r, "I"), bad(r, second)) for r in rows]
    tab = Counter(flags)
    more, fewer = tab[True, False], tab[False, True]
    p = w.mcnemar(more, fewer)
    effect = "open" if p >= ALPHA else ("more" if more > fewer else "fewer")
    panel = [sum(x - y for x, y in flags[i : i + N // 2]) for i in (0, N // 2)]
    return (
        *key,
        "I",
        second,
        tab[False, False],
        tab[True, True],
        more,
        fewer,
        *panel,
        f"{p:.12g}",
        effect,
    )


def validation(groups):
    out = [(*IDENT, "method", "fits", "return", "anchor_return")]
    for key, rows in groups.items():
        require(
            key[0] in w.OLD and len(rows) == PANELS["validation"], "validation count"
        )
        for row in rows:
            require(
                row.values[0] == row.values[1] and row.picks[0] == row.picks[1],
                "old task mismatch",
            )
        for name, sign, value, anchor, *_ in describe(rows):
            if sign == 1:
                out.append((*key, name, len(rows), value, anchor))
    require(len(groups) == CELLS, "missing validation setting")
    return text(out)


def decisions(comparisons):
    table = [
        (
            "method",
            "settings",
            "required_gains",
            "gains",
            "settings_passed",
            "recommend",
        )
    ]
    for method, others in (("S", "KXP"), ("I", "ASHKP")):
        passes = Counter()
        seen = set()
        for row in comparisons:
            if row[3] == method and row[4] in others:
                seen.add(row[:5])
                passes[row[:3]] += int(row[-1] == "gain")
        require(
            len(seen) == CELLS * len(others) and len(passes) == CELLS,
            "recommendation family",
        )
        cells = sum(n == len(others) for n in passes.values())
        table.append(
            (method, CELLS, len(seen), sum(passes.values()), cells, int(cells == CELLS))
        )
    return table


def summaries(groups):
    head = (*IDENT, "first", "second")
    matrix = [
        (
            *IDENT,
            "method",
            "sign",
            "return",
            "anchor_return",
            "outside_training",
            "outside_combined",
        )
    ]
    choices = [(*IDENT, "method", "sign", *RULES, "different_across_signs")]
    upper_bounds = [
        (
            *IDENT,
            "step",
            "legal",
            "perfect_sign",
            "best_common",
            "information",
            "strict_gap",
        )
    ]
    comparisons = [
        (
            *head,
            "laws",
            "mean",
            "a",
            "b",
            "low",
            "high",
            "median",
            "median_low",
            "median_high",
            "risk",
            "reverse_risk",
            "risk_flag",
            "reverse_risk_flag",
            "verdict",
        )
    ]
    cases = [
        (
            *head,
            "severe",
            "reverse",
            "both",
            "negative_sign",
            "positive_sign",
            "minimum",
            "panel",
            "index",
            "sign",
            "worst_103",
            "maximum",
        )
    ]
    events = [
        (
            *head,
            "neither",
            "both",
            "first_only",
            "second_only",
            "change_a",
            "change_b",
            "exact_p",
            "direction",
        )
    ]
    for key, rows in groups.items():
        require(
            key[0] in FAMILIES and [r.index for r in rows] == list(range(N // 2)) * 2,
            "independent law count",
        )
        matrix.extend((*key, *row) for row in describe(rows))
        for name in ("K", "S", "X", "A", "I", "J", "O"):
            changes = sum(r.picks[0][name] != r.picks[1][name] for r in rows)
            for j, sign in enumerate(SIGNS):
                counts = Counter(r.picks[j][name] for r in rows)
                choices.append(
                    (*key, name, sign, *(counts[i] for i in range(7)), changes)
                )
        for end in (key[-1], key[-1] - 84):
            cols = list(zip(*(r.bounds[end] for r in rows), strict=True))
            upper_bounds.append((*key, end, *map(st.fmean, cols[:-1]), sum(cols[-1])))
        for pair in PRIMARY + DESCRIPTIVE:
            estimates, tail = summarize(key, rows, pair)
            comparisons.append(estimates)
            cases.append(tail)
        events.extend(harm(key, rows, second) for second in ("A", "S"))
    require(len(groups) == CELLS and FAMILY == 72 and len(events) == 17, "family sizes")
    return {
        name + ".tsv": text(table)
        for name, table in (
            ("matrix", matrix),
            ("choices", choices),
            ("oracle", upper_bounds),
            ("contrasts", comparisons),
            ("cases", cases),
            ("harm", events),
            ("decisions", decisions(comparisons[1:])),
        )
    }
