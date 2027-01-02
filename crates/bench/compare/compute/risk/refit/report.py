"""Evaluate paired claims on complete independent pools."""

from collections import defaultdict
from statistics import fmean

import quality as q
from bridge import BANDS, BLIND, bounds, lower, table, tail
from policies import variants

BASE = ("Guard", "Count", "Quota", "Primitive", "Interrupt", "Length", "Suffix")
REFERENCES = {
    "Refit": (*BASE, "Same"),
    "CountRefit": (*BASE, "SameCount", "Refit", "Uniform", "Random"),
}
MIDDLE = {"Refit": ("Guard", "Same"), "CountRefit": ("Count", "SameCount")}
DIAGNOSTIC = [
    ("AtGuard", "Guard"),
    ("Refit", "Force"),
    ("CountRefit", "Force"),
    ("Fit96", "Old96"),
    ("Fit192", "Old192"),
]


def gain_gate(changed, first, second, normal, boot, finite):
    return int(changed >= 10 and min(first, second, normal, boot) > 0), int(finite > 0)


def tests(groups, work):
    vectors = {}
    checks = [q.HARM.split()]
    for k, controls in REFERENCES.items():
        for r in controls:
            for b in q.SUPPORT:
                checks.append(q.check_range(groups[b], b, k, r)[0])
            for b in (0, 4) if r in MIDDLE[k] else (0,):
                vectors[k, r, b] = q.block(
                    [x[k][0] - x[r][0] for _, x, _ in groups[b]], 2 if b else 6
                )
    columns = "rule control range changed panel1 panel2 gain normal_lo bootstrap_lo finite_lo met finite"
    gains = [columns.split()]
    for ((k, r, b), d), boot in zip(
        vectors.items(), q.bootstrap(work, vectors.values()), strict=True
    ):
        a, c = q.split(d)
        gain, normal, _ = bounds(d, 0.05)
        finite = lower(d, q.SUPPORT[b][1] if b else q.WIDTH)
        n = sum(abs(v) > 1e-8 for v in d)
        row = k, r, BANDS.get(b, "equal"), n, a, c, gain, normal, boot, finite
        gains.append((*row, *gain_gate(n, a, c, normal, boot, finite)))
    decisions = [["rule", "gains", "ranges", "finite", "status"]]
    for k in REFERENCES:
        won, safe = [
            all(x[-2] for x in rows[1:] if x[0] == k) for rows in (gains, checks)
        ]
        finite = all(x[-1] for x in gains + checks if x[0] == k)
        status = (
            "unresolved"
            if not (won and safe)
            else "supported"
            if finite
            else "provisional"
        )
        decisions.append((k, int(won), int(safe), int(finite), status))
    return {
        "gains.tsv": table(gains),
        "ranges.tsv": table(checks),
        "decision.tsv": table(decisions),
    }


def summarize(data, pick, work):
    groups = defaultdict(list)
    for name in BLIND:
        for kind in ("main", "transfer"):
            for pool in data[name, kind]:
                rows = list(variants(pool, pick))
                for k in rows[0][1]:
                    expected = {"96": 12960, "192": 23328}.get(k[3:], 18144)
                    q.require(
                        sum(c[k] for _, _, c in rows) == expected, "deployment bill"
                    )
                if kind == "main":
                    groups[0].extend(rows)
                for row in rows:
                    groups[row[0].band].append(row)
    matrix = [q.MATRIX.split()]
    effects = [q.EFFECT.split()]
    branches = [
        ["range", "rule", "n", "triggered", "empty", "via_trigger", "via_retention"]
    ]
    pairs = [(k, r) for k, refs in REFERENCES.items() for r in refs] + DIAGNOSTIC
    for b, rows in sorted(groups.items()):
        label = BANDS.get(b, "equal")
        kind = "transfer" if b == 5 else "main"
        for k, match in (("Refit", "Same"), ("CountRefit", "SameCount")):
            empty = switched = 0
            a = []
            c = []
            for x, y, bill in rows:
                slot = 2 if k == "Refit" else bill["count_slot"]
                h, n = x.counts[slot]
                trigger = not n or 64 * h > n * pick[k]
                empty += n == 0
                switched += trigger
                a.append(y[k][0] - y[match][0])
                c.append(y[k][0] - x.views[slot]["Primitive"][0])
                q.require((c[-1] if trigger else a[-1]) == 0, "branch identity")
            branches.append([label, k, len(rows), switched, empty, fmean(a), fmean(c)])
        n = len(rows) // 2
        for panel, part in (("blind1", rows[:n]), ("blind2", rows[n:]), ("both", rows)):
            for k in part[0][1]:
                metrics = list(zip(*(y[k] for _, y, _ in part), strict=True))
                reward = metrics[0]
                matrix.append(
                    [
                        panel,
                        kind,
                        label,
                        k,
                        len(part),
                        fmean(c[k] for _, _, c in part),
                        *map(fmean, metrics),
                        sum(v < -200 for v in reward),
                        tail(reward),
                    ]
                )
        for k, r in pairs:
            effects.append(
                [kind, label, k, r, *q.effects(rows, 6 if b in (0, 5) else 2, k, r)]
            )
    return {
        "branches.tsv": table(branches),
        "matrix.tsv": table(matrix),
        "effects.tsv": table(effects),
    } | tests(groups, work)
