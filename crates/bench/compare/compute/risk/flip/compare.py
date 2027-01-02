"""Separate the primary within-task mechanism tests from deployment checks."""

from math import exp, fsum, lgamma, log, log1p, sqrt
from statistics import fmean, stdev

from analysis import ORDERS, table, tail

from audit import BANDS, LABELS

ALPHA = 0.05 / 14
PRICES = ("none", "half", "all")


def cliff(b):
    return b in (0, 1, 6)


def tune(dev, val):
    scores = [
        [
            "cap",
            "family",
            "phase",
            "reservation",
            "order",
            "reward",
            "severe",
            "calls",
            "U",
            "F",
        ]
    ]
    locked = ""
    for cap in (4, 2):
        for family in (True, False):
            u, f = range(3), range(9)
            cut = -1000 if family else -200
            for phase, panel, limit in (
                ("development", dev, 2),
                ("validation", val, 1),
            ):
                stats = []
                for j in range(9):
                    cell = [
                        r
                        for i, r in enumerate(panel[cap, f"F{j}"])
                        if cliff(i % 5) == family
                    ]
                    stats.append(
                        (
                            fmean(r.reward for r in cell),
                            sum(r.reward < cut for r in cell),
                            sum(r.calls for r in cell),
                        )
                    )
                rank = sorted(range(9), key=lambda j: (-stats[j][0], stats[j][1], j))
                u = [j for j in rank if j in u][:limit]
                f = [j for j in rank if j in f][:limit]
                for j, z in enumerate(stats):
                    scores.append(
                        [
                            cap,
                            "Cliff" if family else "Bridge",
                            phase,
                            PRICES[j // 3],
                            ORDERS[j % 3],
                            *z,
                            int(j in u),
                            int(j in f),
                        ]
                    )
            locked += f"{u[0]}{f[0]}"
    return locked, table(scores)


def upper(k, n):
    if n == 0:
        return None
    if k == n:
        return 1.0
    if k == 0:
        from math import expm1

        return -expm1(log(ALPHA) / n)
    terms = [lgamma(n + 1) - lgamma(i + 1) - lgamma(n + 1 - i) for i in range(k + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(55):
        p = (lo + hi) / 2
        if (
            fsum(exp(a + i * log(p) + (n - i) * log1p(-p)) for i, a in enumerate(terms))
            > ALPHA
        ):
            lo = p
        else:
            hi = p
    return hi


def interval(x):
    center = fmean(x)
    radius = 2.691 * stdev(x) / sqrt(len(x))
    return center, center - radius, center + radius


METRICS = ("reward", "goal", "fall", "repeat", "reset")
HEAD = ["cap", "band", "method", "reference", "panel1", "panel2", "wins", "losses"]
HEAD += [m + a for m in METRICS for a in ("", "_lo", "_hi")]
HEAD += [
    "trap",
    "worst5",
    "added",
    "removed",
    "upper",
    "exposed",
    "cond_upper",
    "worst",
    "panel",
    "index",
    "capped",
    "bounded",
    "blocked",
]


def contrast(x, y, b):
    n = len(x)
    size = n // 2
    cut = -1000 if cliff(b) else -200
    pairs = list(zip(x, y, strict=True))
    d = [a.reward - z.reward for a, z in pairs]
    wins = sum(v > 1e-9 for v in d)
    losses = sum(v < -1e-9 for v in d)
    panel = (fmean(d[:size]), fmean(d[size:]))
    ranges = [
        interval([getattr(a, k) - getattr(z, k) for a, z in pairs]) for k in METRICS
    ]
    reward, goal, fall, repeat, reset = ranges
    trap = fmean(a.trap - z.trap for a, z in pairs)
    tail_change = tail(x) - tail(y)
    added = sum(a.reward < cut <= z.reward for a, z in pairs)
    removed = sum(z.reward < cut <= a.reward for a, z in pairs)
    exposed = sum(z.reward >= cut for z in y)
    limit = upper(added, n)
    cond = upper(added, exposed)
    worst = min(d)
    panel_id, j = divmod(d.index(worst), size)
    capped = fmean(max(-99, min(99, v)) for v in d)
    bounded = reward[0] - 12800 * sqrt(-log(ALPHA) / (2 * n))
    checks = {
        "sparse": wins + losses < 10 or reward[1] == reward[2],
        "direction": min(panel) <= 0,
        "return": reward[1] <= 0,
        "goal": goal[1] <= -0.01,
        "fall": fall[2] >= 0.005,
        "repeat": repeat[2] >= 0.01,
        "reset": reset[2] >= 1.0,
        "trap": trap > 0.005,
        "tail": tail_change < -5.0,
        "severe": limit >= 0.005,
    }
    blocked = [k for k, v in checks.items() if v]
    row = [
        *panel,
        wins,
        losses,
        *[z for t in ranges for z in t],
        trap,
        tail_change,
        added,
        removed,
        limit,
        exposed,
        "NA" if cond is None else cond,
        worst,
        panel_id + 1,
        j * 7 + b,
        capped,
        bounded,
        ",".join(blocked) or "none",
    ]
    status = "unresolved" if checks["sparse"] else "blocked" if blocked else "clear"
    return row, status, cond is not None and cond < 0.005


def matrix(cell, b):
    cut = -1000 if cliff(b) else -200
    return [
        len(cell),
        sum(r.calls for r in cell),
        fsum(-r.reward - 99 * (r.fall + r.repeat) for r in cell),
        sum(r.missing > 0 for r in cell),
        *[sum(getattr(r, k) for r in cell) for k in ("absent", "trap", "lock")],
        sum(r.reward < cut for r in cell),
        fmean(max(0, cut - r.reward) for r in cell),
        min(r.reward for r in cell),
        tail(cell),
        *[fmean(getattr(r, k) for r in cell) for k in (*METRICS, "stay")],
    ]


def summarize(first, second):
    matrix_rows = [
        [
            "cap",
            "band",
            "method",
            "n",
            "calls",
            "lookups",
            "gaps",
            "absent",
            "trap",
            "lock",
            "severe",
            "shortfall",
            "min",
            "worst5",
            "reward",
            "goal",
            "fall",
            "repeat",
            "reset",
            "stay",
        ]
    ]
    groups = [["cap", "band", "method", "warning", "n", "dormant", "assigned"]]
    effects = [HEAD]
    decisions = [
        [
            "cap",
            "band",
            "Oa",
            "Local",
            "U",
            "F",
            "Both",
            "conditional",
            "primary",
            "practical",
        ]
    ]
    for b, band in enumerate(BANDS):
        for c in (4, 2):
            rows = {}
            for m in ("B", *LABELS) if c == 4 else LABELS:
                cap = 0 if m == "B" else c
                x = first[cap, m][b::7] + second[cap, m][b::7]
                rows[m] = x
                matrix_rows.append([cap, band, m, *matrix(x, b)])
                if m in ("Local", "Flip", "Watch", "WatchFlip"):
                    for group in ("none", "outside", "active"):
                        subgroup = [r.assigned for r in x if r.group == group]
                        groups.append(
                            [
                                cap,
                                band,
                                m,
                                group,
                                len(subgroup),
                                subgroup.count(0),
                                sum(subgroup),
                            ]
                        )
            results = {}
            for method, refs in (
                ("Flip", ("Oa", "Local", "U", "F", "Both")),
                ("WatchFlip", ("Both", "Watch")),
            ):
                for m in refs:
                    cell, status, safe = contrast(rows[method], rows[m], b)
                    effects.append([c, band, method, m, *cell])
                    if method == "Flip":
                        results[m] = (status, safe)
            primary = all(results[m][0] == "clear" for m in ("Oa", "Local"))
            relevant = [key for key in results if key != "Both" or not cliff(b)]
            conditional = all(results[m][1] for m in relevant)
            deploy = conditional and all(results[m][0] == "clear" for m in relevant)
            decisions.append(
                [
                    c,
                    band,
                    *[v[0] for v in results.values()],
                    int(conditional),
                    int(primary),
                    int(deploy),
                ]
            )
    return {
        "matrix.tsv": table(matrix_rows),
        "exposure.tsv": table(groups),
        "effects.tsv": table(effects),
        "decisions.tsv": table(decisions),
    }
