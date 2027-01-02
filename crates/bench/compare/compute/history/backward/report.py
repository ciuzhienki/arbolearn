"""Paired development summaries and the prespecified stop decision."""

from itertools import product
from math import comb, fsum, sqrt

from audit import select
from world import DENOMINATOR, PHASES, TASKS, require, text


def upper(k, n):
    """Invert the binomial lower tail for a one-sided simultaneous bound."""
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        tail = fsum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
        if tail > 0.05 / 4:
            lo = p
        else:
            hi = p
    return hi


def fmt(x):
    return f"{x:.9f}"


def mean(values):
    return fsum(values) / len(values)


def difference(rows, control):
    require([a.job for a in rows] == [b.job for b in control], "unpaired law")
    return [
        (sum(a.starts) - sum(b.starts)) / (len(a.starts) * DENOMINATOR)
        for a, b in zip(rows, control, strict=True)
    ]


def stats(d):
    n = len(d)
    delta = mean(d)
    se = sqrt(fsum((v - delta) ** 2 for v in d) / (n * (n - 1)))
    return delta, se, sum(v <= -0.025 for v in d)


def gate(n, d, checks):
    delta, se, harm = stats(d)
    gain = (
        delta >= 0.005 and delta > 2 * se and min(checks) >= 0 if n == 1 else delta >= 0
    )
    risk = harm <= 3 and min(d) > -0.1
    return gain, risk


def laws(groups):
    rows = [
        (
            "task",
            "phase",
            "n",
            "distinct",
            "duplicate_pairs",
            "match_develop",
            "match_validate",
        )
    ]
    for task in TASKS:
        previous = {}
        for phase in ("develop", "validate", "original", "refit"):
            keys = []
            for row in groups[phase, task, 1, "R"]:
                key = row.job.law
                if phase == "refit":
                    shift = (32, 32, -32) if task == "maintenance" else (24, -40)
                    key = tuple(v + b for v, b in zip(key, shift, strict=True))
                keys.append(key)
            pairs = sum(keys[:i].count(v) for i, v in enumerate(keys))
            match = [
                sum(v in previous.get(p, ()) for v in keys)
                for p in ("develop", "validate")
            ]
            rows.append((task, phase, len(keys), len(set(keys)), pairs, *match))
            previous[phase] = set(keys)
    return text(rows)


def summaries(groups):
    selected = select(groups)
    fixed = {}
    for line in selected.splitlines()[1:]:
        task, n, t, c = line.split("\t")
        fixed[task, int(n)] = t, c
    policies = [
        (
            "phase",
            "task",
            "budget",
            "method",
            "fits",
            "held_out",
            "seen",
            "worst_start",
            "delta_C",
            "severe_C",
            "minimum_C",
        )
    ]
    costs = [
        (
            "phase",
            "task",
            "budget",
            "method",
            "fits",
            "label_reads",
            "qr_fits",
            "scores",
            "lookups",
            "prepare_ns",
            "score_ns",
            "policy_ns",
        )
    ]
    decisions = [
        (
            "task",
            "budget",
            "T",
            "C",
            "R_T",
            "R_P",
            "R_M",
            "R_C",
            "se",
            "lower",
            "upper",
            "severe",
            "upper_risk",
            "minimum",
            "mean_gate",
            "risk_gate",
            "admit",
        )
    ]
    cases = [
        (
            "task",
            "budget",
            "C",
            "worst_law",
            "offsets",
            "R",
            "control",
            "minimum",
            "without_worst",
            "worst_start_law",
            "context",
            "status",
            "R_minus_C_at_start",
            "down_starts",
            "all_starts",
        )
    ]
    for (phase, task, n, m), rows in groups.items():
        tests = [r.test for r in rows]
        budget = 32 * n * len(rows[0].job.train)
        expected = PHASES.get(phase, PHASES["screen"])
        require(
            len(rows) == expected and all(v.job.index == i for i, v in enumerate(rows)),
            "law count",
        )
        _, c = fixed[task, n]
        d = difference(rows, groups[phase, task, n, c])
        floor = min(min(r.starts) for r in rows) / DENOMINATOR
        policies.append(
            (
                phase,
                task,
                budget,
                m,
                len(rows),
                fmt(mean(tests)),
                fmt(mean([r.seen for r in rows])),
                fmt(floor),
                fmt(mean(d)),
                stats(d)[2],
                fmt(min(d)),
            )
        )
        fit_count = 0 if phase == "transfer" else len(rows)
        timings = [
            sum(clk) if fit_count else 0
            for clk in zip(*(r.clocks for r in rows), strict=True)
        ]
        evals = 16 * (len(rows[0].job.train) + len(rows[0].job.test)) * len(rows)
        costs.append(
            (
                phase,
                task,
                budget,
                m,
                fit_count,
                fit_count * budget,
                fit_count * 8 * int(m in ("R", "M")),
                fit_count * 384,
                evals,
                *timings,
            )
        )

    for task, n in product(TASKS, (1, 4)):
        t, c = fixed[task, n]
        rows = groups["refit", task, n, "R"]
        ctrl = groups["refit", task, n, c]
        d = difference(rows, ctrl)
        delta, se, harm = stats(d)
        checks = [
            mean(difference(rows, groups["refit", task, n, k])) for k in (t, "P", "M")
        ]
        gains, risk = gate(n, d, checks)
        values = [*checks, delta, se, delta - 2.58 * se, delta + 2.58 * se]
        decisions.append(
            (
                task,
                n * 256,
                t,
                c,
                *map(fmt, values),
                harm,
                fmt(upper(harm, len(d))),
                fmt(min(d)),
                int(gains),
                int(risk),
                int(gains and risk),
            )
        )
        i = d.index(min(d))
        worst = rows[i]
        changes = [
            (x - y, idx, k)
            for idx, (a, b) in enumerate(zip(rows, ctrl, strict=True))
            for k, (x, y) in enumerate(zip(a.starts, b.starts, strict=True))
        ]
        change, law, where = min(changes)
        offsets = ",".join(map(str, worst.job.law))
        cases.append(
            (
                task,
                n * 256,
                c,
                i,
                offsets,
                fmt(worst.test),
                fmt(ctrl[i].test),
                fmt(d[i]),
                fmt(mean(d[:i] + d[i + 1 :])),
                law,
                rows[law].job.test[where // 4],
                where % 4,
                fmt(change / DENOMINATOR),
                sum(x < 0 for x, _, _ in changes),
                len(changes),
            )
        )
    return {
        "selected.tsv": selected,
        "matrix.tsv": text(policies),
        "costs.tsv": text(costs),
        "decision.tsv": text(decisions),
        "cases.tsv": text(cases),
        "laws.tsv": laws(groups),
    }
