"""Paired streams, simultaneous uncertainty bounds, and operation counts."""

import math
import statistics as st
from functools import lru_cache

from scoring import METHODS, NAMES, STEPS, require

EPS = 1e-12
BUDGETS = (8, 16)
PAIRS = (
    ("mean", "mixed"),
    ("mean", "mode"),
    ("mean", "greedy"),
    ("mode", "mixed"),
    ("final", "mixed"),
    ("later", "mixed"),
    ("front", "mixed"),
    *(
        ("aligned", x)
        for x in (
            "random",
            "cross",
            "immediate",
            "greedy",
            "plan",
            "selected",
            "fixed",
            "wide",
        )
    ),
    ("cross", "random"),
    ("immediate", "greedy"),
    ("immediate", "random"),
    ("wide", "greedy"),
    ("wide", "immediate"),
)
ERROR = 0.025 / (8 * len(PAIRS))
Z = st.NormalDist().inv_cdf(1 - ERROR)


def row(*fields):
    return (
        "\t".join(f"{v:.9f}" if isinstance(v, float) else str(v) for v in fields) + "\n"
    )


@lru_cache
def upper(count):
    require(0 <= count <= 384, "invalid event count")
    if count == 384:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(55):
        p = (low + high) / 2
        tail = math.fsum(
            math.comb(384, k) * p**k * (1 - p) ** (384 - k) for k in range(count + 1)
        )
        if tail > ERROR:
            low = p
        else:
            high = p
    return high


def choose(values):
    return next(m for m in METHODS if values[m] >= max(values.values()) - EPS)


def grid(tag, samples):
    table = ""
    choice = {}
    for j, budget in enumerate(BUDGETS):
        values = {m: st.fmean(b[j][m][0] for s in samples for b in s) for m in METHODS}
        for m in METHODS:
            table += row(tag, budget, m, values[m])
        choice[budget] = choose(values)
    return table, choice


def contrast(key, samples):
    require(
        len(samples) == 768 and all(len(v) == 8 for v in samples), "sample dimensions"
    )
    d = [st.fmean(s) for s in samples]
    bias = d[::2], d[1::2]
    a, b = st.fmean(d[:384]), st.fmean(d[384:])
    mean = st.fmean(d)
    se = math.sqrt(sum(st.variance(x) for x in bias) / 1536)
    lower, upper_bound = mean - Z * se, mean + Z * se
    direction = int(se > 0 and min(lower, a, b) > 0) - int(
        se > 0 and max(upper_bound, a, b) < 0
    )
    wins = sum(x > EPS for x in d)
    losses = sum(x < -EPS for x in d)
    period = list(map(st.fmean, zip(*samples, strict=True)))
    report = row(
        *key,
        mean,
        lower,
        upper_bound,
        se,
        a,
        b,
        *(st.fmean(x) for x in bias),
        wins,
        len(d) - wins - losses,
        losses,
        min(d),
        min(map(min, samples)),
        period[0],
        st.fmean(period[1:]),
        period.index(min(period)) + 1,
        min(period),
        direction,
    )
    flags = [[v < -1 / 32 - EPS for v in s] for s in samples]
    count = [sum(map(any, flags[j::2])) for j in range(2)]
    bounds = list(map(upper, count))
    safe = max(bounds) < 0.05
    risks = row(
        *key,
        *count,
        *bounds,
        int(safe),
        *(sum(map(any, (f[1:] for f in flags[j::2]))) for j in range(2)),
        *(sum(batch) for batch in zip(*flags, strict=True)),
    )
    return report, risks, (direction == 1, safe)


def compare(data, choices):
    keys = "schedule", "visits", "method", "control"
    out = row(
        *keys,
        "delta",
        "lower",
        "upper",
        "se",
        "panel_a",
        "panel_b",
        "bias75",
        "bias25",
        "wins",
        "ties",
        "losses",
        "worst_stream",
        "worst_batch",
        "first",
        "later",
        "period",
        "period_mean",
        "direction",
    )
    risks = row(
        *keys,
        "severe75",
        "severe25",
        "upper75",
        "upper25",
        "safe",
        "warm75",
        "warm25",
        *(f"batch{i + 1}" for i in range(8)),
    )
    summary = row(
        "schedule", "visits", "method", "score", "final_error", "untried", "tried_error"
    )
    cross = row("schedule", "visits", "mean_front_later_mixed")
    flags = {}
    for law in ("sudden", "noisy"):
        for j, n in enumerate(BUDGETS):
            ds = {}
            for m in NAMES:
                values = [v[j][m] for s in data[law] for v in s]
                score, bad, absent = map(st.fmean, zip(*values, strict=True))
                summary += row(law, n, m, score, bad, absent, bad - absent)
                ds[m] = [r[0] for r in values]
            ds["selected"] = ds[choices[n]]
            cross += row(
                law,
                n,
                st.fmean(
                    a - b - c + d
                    for a, b, c, d in zip(
                        ds["mean"], ds["front"], ds["later"], ds["mixed"], strict=True
                    )
                ),
            )
            for m, r in PAIRS:
                key = law, n, m, r
                delta = [x - y for x, y in zip(ds[m], ds[r], strict=True)]
                trials = [delta[k : k + 8] for k in range(0, len(delta), 8)]
                line, counts, flags[key] = contrast(key, trials)
                out += line
                risks += counts
    return {
        "summary.tsv": summary,
        "interaction.tsv": cross,
        "contrasts.tsv": out,
        "risks.tsv": risks,
        "decisions.tsv": gates(flags),
    }


def gates(flags):
    require(len(flags) == 80, "contrast count")
    summary = row("claim", "required", "gain", "safe", "both", "pass")
    continuation = ("random", "immediate", "fixed")
    strong = (*continuation, "greedy", "plan", "wide", "selected")
    for label, m, refs in (
        ("readout", "mean", ("mixed",)),
        *((ref, "aligned", (ref,)) for ref in continuation),
        ("continuation", "aligned", continuation),
        ("practical", "aligned", strong),
    ):
        checks = [
            flags[s, n, m, r]
            for s in ("sudden", "noisy")
            for n in BUDGETS
            for r in refs
        ]
        passed = sum(map(all, checks))
        summary += row(
            label,
            len(checks),
            *map(sum, zip(*checks, strict=True)),
            passed,
            int(passed == len(checks)),
        )
    return summary


def costs(runs):
    shared = row(
        "panel",
        "streams",
        "games",
        "logged_steps",
        "calibration_games",
        "fits",
        "sessions",
        "exp_guesses",
        "exp_cues",
        "paired_guesses",
        "paired_cues",
        "fair_reports",
        "extra_guesses",
        "exp_steps",
        "random_steps",
        "aligned8_steps",
        "aligned16_steps",
        "fixed_steps",
        "extra_steps",
        "all_steps",
        "scores",
        "continuations",
        "policy_evaluations",
        "selection_scores",
    )
    for tag, _, n in runs:
        tune = tag in ("develop", "validate")
        count = n if tune else n * 2
        shared += row(
            tag,
            count,
            64 * count,
            448 * count,
            56 * count,
            *(
                v * count * 8
                for v in (
                    1,
                    170,
                    2816,
                    1152,
                    1408,
                    576,
                    576,
                    1152,
                    *STEPS,
                    sum(STEPS),
                    340,
                    168,
                    28,
                    20 if tune else 0,
                )
            ),
        )
    table = row(
        "visits",
        "method",
        "fits",
        "games",
        "calibration_games",
        "guesses",
        "cues",
        "fair_reports",
        "continuation_actions",
        "steps",
        "scores",
        "continuations",
        "validation_streams",
    )
    for n in BUDGETS:
        full = 896 + 264 * n
        total = 128 + 168 * n
        cues = (full - total) // 2
        for m in NAMES:
            if m in ("greedy", "plan"):
                work = (0, 0, 0, 0, 0, 340, 168 if m == "plan" else 0)
            elif m in ("immediate", "wide"):
                length = full if m == "wide" else total
                work = (length // 2, 0, 0, 0, length, 0, 0)
            elif m in ("aligned", "random", "cross", "fixed"):
                fair = {"random": cues // 2, "cross": 192}.get(m, 0)
                work = (
                    total // 2,
                    cues // 2,
                    fair,
                    cues,
                    full,
                    336 if m == "fixed" else 0,
                    0,
                )
            else:
                work = (total, cues, 0, cues, full, 0, 0)
            table += row(
                n, m, 8, 64, 56, *(x * 8 for x in work), 128 if m in METHODS else 0
            )
    return {"costs.tsv": shared, "deployment.tsv": table}
