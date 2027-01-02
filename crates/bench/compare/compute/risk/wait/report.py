"""Separate two confirmatory contrasts from implementation and transfer diagnostics."""

from math import exp, fsum, lgamma, log, log1p
from statistics import fmean, stdev

from analysis import BANDS, ORDERS, sign, table, tail
from evidence import LABELS

BANDS6 = (*BANDS, "Shift")
REFERENCES = ("Ua", "Fa", "Aa", "Oa", "P")
PAIRS = [
    ("Anchor", "Menu"),
    ("Both", "Anchor"),
    ("Both", "Check"),
    ("Check", "Menu"),
    ("Wide", "Both"),
    ("Both", "Raw"),
]
PAIRS.extend(("Both", k) for k in (*REFERENCES, "B", "U", "F", "A", "O"))
METRICS = ("reward", "goal", "fall", "repeat", "trap", "lock", "reset", "stay")
RULES = ("none", "half", "all")


def severe(r, b):
    return r.reward < (-1000 if b < 2 else -200)


def tune(dev, val):
    rows = [
        [
            "cap",
            "phase",
            "reservation",
            "order",
            "price",
            "return",
            "severe",
            "calls",
            "uniform",
            "fixed",
        ]
    ]
    locked = ""
    for c in (4, 2):
        u, f = range(3), range(9)
        for phase, panel, limit in (("development", dev, 2), ("validation", val, 1)):
            cells = {}
            for j in range(9):
                for label in ("F", "Fa"):
                    y = panel[c, label + str(j)]
                    cells[j, label] = (
                        fmean(r.reward for r in y),
                        sum(severe(r, i % 5) for i, r in enumerate(y)),
                        sum(r.calls for r in y),
                    )
            rank = sorted(
                range(9),
                key=lambda j: (
                    -cells[j, "F"][0] - cells[j, "Fa"][0],
                    cells[j, "F"][1] + cells[j, "Fa"][1],
                    j,
                ),
            )
            u = [j for j in rank if j in u][:limit]
            f = [j for j in rank if j in f][:limit]
            for (j, label), metrics in cells.items():
                rows.append(
                    (
                        c,
                        phase,
                        RULES[j // 3],
                        ORDERS[j % 3],
                        label,
                        *metrics,
                        int(j in u),
                        int(j in f),
                    )
                )
        locked += f"{u[0]}{f[0]}"
    return locked, table(rows)


def upper(k, n):
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    terms = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) for i in range(k + 1)]
    for _ in range(50):
        p = (lo + hi) / 2
        if (
            fsum(exp(q + j * log(p) + (n - j) * log1p(-p)) for j, q in enumerate(terms))
            > 0.0125
        ):
            lo = p
        else:
            hi = p
    return hi


def interval(x):
    center = fmean(x)
    half = 2.242 * stdev(x) / len(x) ** 0.5
    return center, center - half, center + half


def matrix(c, m, rows):
    for i, band in enumerate(BANDS6):
        cell = rows[i::6]
        yield (
            c,
            m,
            band,
            len(cell),
            sum(r.calls for r in cell),
            sum(-r.reward - 99 * (r.fall + r.repeat) for r in cell),
            sum(bool(r.missing) for r in cell),
            *[sum(getattr(r, k) for r in cell) for k in ("absent", "trap", "lock")],
            sum(severe(r, i) for r in cell),
            tail(cell),
            *[
                fmean(getattr(r, k) for r in cell)
                for k in ("reward", "goal", "fall", "repeat", "reset", "stay")
            ],
        )


def cells(c, left, right, x, y):
    for i, band in enumerate(BANDS6):
        a, b = x[i::6], y[i::6]
        pairs = list(zip(a, b, strict=True))
        delta = [r.reward - s.reward for r, s in pairs]
        worst = min(range(len(delta)), key=delta.__getitem__)
        mean = fmean(delta)
        gain = tail(a) - tail(b)
        new = sum(severe(r, i) > severe(s, i) for r, s in pairs)
        removed = sum(severe(r, i) < severe(s, i) for r, s in pairs)
        bound = upper(new, len(a))
        wins = sum(r.trap < s.trap for r, s in pairs)
        losses = sum(r.trap > s.trap for r, s in pairs)
        fall = fmean(r.fall - s.fall for r, s in pairs)
        ok = (
            losses - wins <= 0.005 * len(a)
            and fall <= 0.005
            and min(mean, gain) >= -5
            and bound < 0.005
        )
        yield (
            c,
            left,
            right,
            band,
            mean,
            gain,
            fmean(r.goal - s.goal for r, s in pairs),
            fall,
            wins,
            losses,
            new,
            removed,
            bound,
            min(delta),
            1 + worst // 512,
            worst % 512,
            int(ok),
        )


def effect(c, left, right, arms, bands):
    terms = (
        ((1, left), (-1, right))
        if left != "interaction"
        else ((1, "Both"), (-1, "Anchor"), (-1, "Check"), (1, "Menu"))
    )
    size = len(arms["Menu"])
    known = [i for i in range(size) if i % 6 < 5]
    delta = {
        k: [sum(w * getattr(arms[m][i], k) for w, m in terms) for i in known]
        for k in METRICS
    }
    block = {
        k: [fmean(v[i : i + 5]) for i in range(0, len(v), 5)] for k, v in delta.items()
    }
    bounds = {k: interval(v) for k, v in block.items()}
    cols = [c, left, right, *[v for k in METRICS for v in bounds[k]]]
    if left == "interaction":
        return cols + ["NA"] * 11
    safety = all(row[-1] for row in bands[:5])
    shift = bool(bands[5][-1] and bands[5][4] >= 0)
    trap = (left, right) == ("Anchor", "Menu")
    primary = (left, right) in PAIRS[:2]
    values = [-x for x in block["trap"]] if trap else block["reward"]
    n = len(values) // 2
    panels = fmean(values[:n]), fmean(values[n:])
    changed = sum(abs(y) > 1e-9 for y in delta["trap" if trap else "reward"])
    test = sign(delta["trap"].count(-1), delta["trap"].count(1)) if trap else None
    harm = (
        bounds["goal"][1] > -0.01
        and bounds["fall"][2] < 0.005
        and bounds["repeat"][2] < 0.01
    )
    gain = (
        (
            test <= 0.0125
            and bounds["trap"][2] < 0
            and bounds["reward"][0] > 0
            and bounds["reward"][1] > -1
        )
        if trap
        else bounds["reward"][1] > 0
    )
    power = changed >= 10 and stdev(values) > 0
    decision = power and gain and harm and safety and min(panels) > 0
    kind = (
        "primary"
        if primary
        else ("deployment" if right in REFERENCES else "diagnostic")
    )
    return cols + [
        kind,
        *panels,
        changed,
        test if test is not None else "NA",
        int(power),
        int(harm),
        int(safety),
        int(shift),
        int(decision) if kind != "diagnostic" else "NA",
        int(decision and shift) if kind != "diagnostic" else "NA",
    ]


def summarize(one, two):
    values = [
        [
            "cap",
            "method",
            "band",
            "tasks",
            "calls",
            "steps",
            "missing",
            "absent",
            "trap",
            "lock",
            "severe",
            "tail",
            "return",
            "goal",
            "fall",
            "repeat",
            "reset",
            "stay",
        ]
    ]
    banded = [
        [
            "cap",
            "left",
            "right",
            "band",
            "return",
            "tail",
            "goal",
            "fall",
            "wins",
            "losses",
            "new",
            "removed",
            "upper",
            "worst",
            "panel",
            "block",
            "safe",
        ]
    ]
    effects = [
        [
            "cap",
            "left",
            "right",
            *[k + s for k in METRICS for s in ("", "_lo", "_hi")],
            *[
                "kind",
                "panel1",
                "panel2",
                "changed",
                "sign",
                "enough",
                "pooled",
                "bands",
                "shift",
                "known",
                "joint",
            ],
        ]
    ]
    interactions = [
        ["cap", "band", *[k + s for k in METRICS for s in ("", "_lo", "_hi")]]
    ]
    for c in (4, 2):
        data = {m: one[c, m] + two[c, m] for m in LABELS}
        data["B"] = one[0, "B"] + two[0, "B"]
        data["P"] = [
            a if i % 6 < 2 else b
            for i, (a, b) in enumerate(zip(data["Oa"], data["Anchor"], strict=True))
        ]
        for m, v in data.items():
            if m != "B" or c == 4:
                values.extend(matrix(c if m != "B" else 0, m, v))
        for a, b in PAIRS:
            rows = list(cells(c, a, b, data[a], data[b]))
            banded.extend(rows)
            effects.append(effect(c, a, b, data, rows))
        effects.append(effect(c, "interaction", "NA", data, None))
        for i, band in enumerate(BANDS6):
            row = [c, band]
            for k in METRICS:
                contrast = [
                    getattr(a, k) - getattr(b, k) - getattr(d, k) + getattr(e, k)
                    for a, b, d, e in zip(
                        *(data[m][i::6] for m in ("Both", "Anchor", "Check", "Menu")),
                        strict=True,
                    )
                ]
                row.extend(interval(contrast))
            interactions.append(row)
    return {
        "matrix.tsv": table(values),
        "bands.tsv": table(banded),
        "effects.tsv": table(effects),
        "interactions.tsv": table(interactions),
    }
