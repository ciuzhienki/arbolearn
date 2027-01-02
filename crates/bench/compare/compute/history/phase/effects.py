"""Analyze paired policies and the two paths through the checkpoint grids."""

import math
import statistics as st
from collections import Counter
from functools import cache

from phase_data import BLIND, FIXED, PANELS, SLOTS, confirm, e, require, stats

DRAWS = 131072
FAMILY = 108
TAIL = 0.025 / (2 * FAMILY)
Z = st.NormalDist().inv_cdf(1 - TAIL)
N = PANELS["a"] + PANELS["b"]
STRUCTURAL = (
    ("TR", "NR"),
    ("TM", "NM"),
    ("TA", "NA"),
    ("NM", "NR"),
    ("NA", "NM"),
    ("TM", "TR"),
    ("TA", "TM"),
)
CONTRASTS = (
    *(
        ("S", k)
        for k in (
            "reuse",
            "K_TA",
            "U_TA",
            "early",
            "matched",
            "late",
            "H",
            "shift",
            "local",
            "quadratic",
        )
    ),
    ("H", "K_TA"),
    ("H", "K_NR"),
    ("H", "tuned_NR"),
    *((f"{name}_{a}", f"{name}_{b}") for name in ("K", "U") for a, b in STRUCTURAL),
)
RANKED = (
    ("holdout", "NR"),
    ("early", "NR"),
    ("reuse", "TA"),
    ("matched", "NR"),
    ("late", "TA"),
)


def policies(row, fixed):
    h, x, reuse, matched, late = row.choices
    arms = {
        "S": ("TA", h),
        "H": ("NR", h),
        "shift": ("TR", h),
        "early": ("TA", x),
        "reuse": ("TA", reuse),
        "matched": ("TA", matched),
        "late": ("TA", late),
        "tuned_NR": ("NR", fixed[0]),
    }
    for k, rule in (("K", fixed[-1]), ("U", 0)):
        for g in SLOTS:
            arms[f"{k}_{g}"] = (g, rule)
    selected = {name: row.policies[g][index] for name, (g, index) in arms.items()}
    selected["local"], selected["quadratic"] = row.tables
    return selected


def ranking(groups, controls):
    yield (
        "task",
        "budget",
        "method",
        "n",
        "true_observed",
        "bias",
        "best_hit",
        "agreement",
        "same_as_holdout",
        *FIXED,
    )
    for key, rows in groups.items():
        for j, (name, g) in enumerate(RANKED):
            anchor = controls[key][SLOTS.index(g)]
            frequencies = Counter(r.choices[j] for r in rows)
            metrics = [
                confirm.ranking(r.truth[g], r.estimates[j], r.choices[j], anchor)
                for r in rows
            ]
            truth, _, bias, _, hit, agree, pairs = zip(*metrics, strict=True)
            yield (
                *key,
                name,
                len(rows),
                st.fmean(truth),
                st.fmean(bias),
                st.fmean(hit),
                sum(agree) / sum(pairs) if sum(pairs) else "",
                st.fmean(r.choices[j] == r.choices[0] for r in rows),
                *(frequencies[i] for i in range(7)),
            )


@cache
def upper(k, n):
    """Invert P(Binomial(n, p) <= k) at the corrected one-sided probability."""
    require(0 <= k <= n and n > 0, "risk count")
    if k == n:
        return 1.0
    lo, hi = k / n, 1.0
    coefficient = math.log(math.comb(n, k))
    for _ in range(55):
        x = (lo + hi) / 2
        if x >= 1:
            return 1.0
        cdf = term = math.exp(coefficient + k * math.log(x) + (n - k) * math.log1p(-x))
        for i in range(k, 0, -1):
            term *= i * (1 - x) / ((n + 1 - i) * x)
            cdf += term
            if term < 1e-19:
                break
        if cdf > TAIL:
            lo = x
        else:
            hi = x
    return hi


def decision(lo, hi, a, b, loss, gain):
    if lo > stats.USEFUL and min(a, b) > 0:
        return "gain" if loss < 0.01 else "forward_risk"
    if hi < -stats.USEFUL and max(a, b) < 0:
        return "loss" if gain < 0.01 else "reverse_risk"
    if lo > -stats.USEFUL and hi < stats.USEFUL:
        return "parity" if max(loss, gain) < 0.01 else "risk"
    return "no_useful_gain" if hi < stats.USEFUL else "open"


def inference(pairs):
    require(
        len(pairs) == FAMILY and all(len(v) == N for v in pairs.values()), "family size"
    )
    contrasts = [
        (
            "task",
            "budget",
            "first",
            "second",
            "n",
            "change",
            "a",
            "b",
            "normal_low",
            "normal_high",
            "boot_low",
            "boot_high",
            "risk",
            "reverse_risk",
            "verdict",
        )
    ]
    cases = [
        (
            "task",
            "budget",
            "first",
            "second",
            "wins",
            "ties",
            "losses",
            "severe",
            "reverse",
            "scaled_margin",
            "scaled_losses",
            "scaled_gains",
            "worst",
            "worst_panel",
            "worst_fit",
            "best",
            "best_panel",
            "best_fit",
        )
    ]
    tail = math.ceil(TAIL * DRAWS) - 1
    for (key, values), samples in zip(
        pairs.items(), stats.resampled(list(pairs.values()), DRAWS, 90271), strict=True
    ):
        samples.sort()
        l, h = (samples[i] / (N * stats.SCALE) for i in (tail, -tail - 1))
        mean = st.fmean(values)
        a, b = st.fmean(values[: N // 2]), st.fmean(values[N // 2 :])
        radius = Z * st.stdev(values) / math.sqrt(N)
        low, high = mean - radius, mean + radius
        wins, ties, losses, worst, best, neg, pos = stats.sides(values)
        risk, rev = upper(neg, N), upper(pos, N)
        outcome = decision(min(low, l), max(high, h), a, b, risk, rev)
        contrasts.append((*key, N, mean, a, b, low, high, l, h, risk, rev, outcome))
        margin = confirm.span(key[0]) * 0.025
        worst_panel, worst_id = divmod(values.index(worst), N // 2)
        best_panel, best_id = divmod(values.index(best), N // 2)
        cases.append(
            (
                *key,
                wins,
                ties,
                losses,
                neg,
                pos,
                margin,
                sum(v <= -margin for v in values),
                sum(v >= margin for v in values),
                worst,
                BLIND[worst_panel],
                worst_id,
                best,
                BLIND[best_panel],
                best_id,
            )
        )
    return contrasts, cases


def balance(scores):
    for route, labels in (
        ("length_first", ("TR", "TM", "TA")),
        ("length_last", ("NM", "NA", "TA")),
    ):
        start = scores["K_NR"]
        zero, one, two = (scores["K_" + g] for g in labels)
        length, window, phase = (
            (zero - start, one - zero, two - one)
            if route == "length_first"
            else (two - one, zero - start, one - zero)
        )
        ranking = start - scores["H"]
        net = two - scores["H"]
        require(
            abs(ranking + length + window + phase - net) < 1e-12, "return decomposition"
        )
        yield route, ranking, length, window, phase, net


def summarize(groups, controls):
    matrix = [("task", "budget", "method", "return", "stage_zero", "regret", "optimal")]
    paths = [
        (
            "task",
            "budget",
            "path",
            "fixed_minus_H",
            "length",
            "window",
            "timing",
            "K_TA_minus_H",
        )
    ]
    tuned = [
        ("task", "budget", "grid", "rule", "mean", "minus_common", "minus_uniform")
    ]
    pairs = {}
    for key, rows in groups.items():
        task = key[0]
        values = {}
        selections = [policies(r, controls[key]) for r in rows]
        for name in selections[0]:
            metrics = [confirm.evaluate(task, s[name]) for s in selections]
            values[name] = [m[0] for m in metrics]
            matrix.append((*key, name, *map(st.fmean, zip(*metrics, strict=True))))
        means = {key: st.fmean(v) for key, v in values.items()}
        for left, right in CONTRASTS:
            pairs[*key, left, right] = [
                x - y for x, y in zip(values[left], values[right], strict=True)
            ]
        for path in balance(means):
            paths.append((*key, *path))
        for grid, i in zip(SLOTS, controls[key], strict=True):
            score = st.fmean(
                confirm.evaluate(task, r.policies[grid][i])[0] for r in rows
            )
            tuned.append(
                (
                    *key,
                    grid,
                    FIXED[i],
                    score,
                    score - means["K_" + grid],
                    score - means["U_" + grid],
                )
            )
    contrasts, cases = inference(pairs)
    return {
        name + ".tsv": e.data.text(table)
        for name, table in (
            ("matrix", matrix),
            ("balance", paths),
            ("sensitivity", tuned),
            ("ranking", ranking(groups, controls)),
            ("contrasts", contrasts),
            ("cases", cases),
        )
    }
