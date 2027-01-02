"""Check paired pool gains and the predeclared safety limits in every range."""

import subprocess
from collections import defaultdict
from itertools import chain
from statistics import fmean

from bridge import (
    BANDS,
    BLIND,
    HERE,
    RISK,
    RUST,
    bounds,
    lower,
    require,
    table,
    tail,
    upper,
    widths,
)
from rules import SPLITS, variants

COLUMNS = "return goal any repeat reset stay"
MATRIX = f"panel group range rule n calls {COLUMNS} severe tail5"
EFFECT = "group range left right panel1 panel2 gain lo hi fall_change new gone new1 gone1 new2 gone2 losses worst panel draw law"
HARM = "rule control range return_lo goal_lo any_hi repeat_hi reset_hi stay_hi severe_new severe_gone pools_new upper tail_change finite_return_lo finite_any_hi met finite"
GAIN = "rule control measure changed panel1 panel2 change normal_lo bootstrap_lo finite_lo target met finite"
DECISION = "rule gains ranges finite worst_return_range worst_gain status"
CROSS = "range contrast panel1 panel2 gain lo hi fall_change new gone new1 gone1 new2 gone2 losses worst panel draw law"
GAINS = {
    "Quota": [
        "First",
        "Champion",
        "Fixed",
        "Same144",
        "Primitive",
        "Interrupt",
        "Rotation",
        "Turn",
    ],
    "Stop": ["First", "Matched"],
}
REQUIRED = [*GAINS["Quota"], "G96_4", "G192_8"]
RANGES = {"Quota": REQUIRED, "Stop": [*REQUIRED, "Matched", "Quota"]}
SUPPORT = {2: widths(0.02), 3: widths(0.45), 4: widths(0.12)}
WIDTH = fmean(s[1] for s in SUPPORT.values())
THRESHOLDS = (-0.05, -0.01, 0.005, 0.01, 1, 0.01)


def bootstrap(work, vectors):
    source = work / "means.rs"
    sample = (RISK / "minimum/resample.rs").read_text().split("fn bottom(")[0]
    source.write_text(sample + (HERE / "means.rs").read_text())
    binary = work / "means"
    subprocess.run([*RUST, source, "-o", binary], check=True)
    payload = "".join(" ".join(map(str, row)) + "\n" for row in vectors)
    return list(
        map(float, subprocess.check_output([binary], input=payload, text=True).split())
    )


def block(values, k):
    require(len(values) % (2 * k) == 0, "unbalanced paired pools")
    return [sum(values[i : i + k]) / k for i in range(0, len(values), k)]


def split(d):
    n = len(d) // 2
    return fmean(d[:n]), fmean(d[n:])


def effects(rows, k, left, right):
    difference = [x[left][0] - x[right][0] for _, x, _ in rows]
    d = block(difference, k)
    new = gone = losses = 0
    changes = []
    panels = [0] * 4
    for index, (v, (_, x, _)) in enumerate(zip(difference, rows, strict=True)):
        place = 2 * int(2 * index >= len(rows))
        panels[place] += x[left][0] < -200 <= x[right][0]
        panels[place + 1] += x[right][0] < -200 <= x[left][0]
        new += x[left][0] < -200 <= x[right][0]
        gone += x[right][0] < -200 <= x[left][0]
        losses += v < -1e-8
        changes.append(x[left][2] - x[right][2])
    case = (0, "NA", "NA", "NA")
    if losses:
        j = difference.index(min(difference))
        x = rows[j][0]
        case = (difference[j], 1 + int(2 * j >= len(rows)), x.draw, x.hazard)
    return [
        *split(d),
        *bounds(d, 0.05),
        fmean(changes),
        new,
        gone,
        *panels,
        losses,
        *case,
    ]


def crossed(rows, k, label):
    contrasts = [(f"G{x}_8", f"G{x}_4") for x in SPLITS]
    for t in (4, 8):
        contrasts.extend(
            (f"G{x}_{t}", f"G{y}_{t}")
            for x, y in (
                ("144", "96"),
                ("192", "144"),
                ("192", "96"),
                ("Two", "96"),
                ("Two", "192"),
            )
        )
    contrasts.append(("G192_8", "G96_4"))
    results = [(label, f"{l}-{r}", *effects(rows, k, l, r)) for l, r in contrasts]

    def interaction(i):
        return [
            x["G192_8"][i] - x["G192_4"][i] - x["G96_8"][i] + x["G96_4"][i]
            for _, x, _ in rows
        ]

    d = block(interaction(0), k)
    results.append(
        (
            label,
            "interaction",
            *split(d),
            *bounds(d, 0.05),
            fmean(interaction(2)),
            *(["NA"] * 11),
        )
    )
    return results


def check_range(rows, b, left, right):
    pairs = [(x[left], x[right]) for _, x, _ in rows]
    limits = []
    for j in range(6):
        diff = block([u[j] - v[j] for u, v in pairs], 2)
        if j == 0:
            gain = fmean(diff)
            finite_return = lower(diff, SUPPORT[b][1])
        if j == 2:
            finite_fall = -lower([-x for x in diff], SUPPORT[b][0])
        limits.append(bounds(diff, 0.05)[1 if j < 2 else 2])
    new = [u[0] < -200 <= v[0] for u, v in pairs]
    gone = sum(v[0] < -200 <= u[0] for u, v in pairs)
    events = sum(any(new[i : i + 2]) for i in range(0, len(new), 2))
    risk = upper(events, len(new) // 2)
    downside = tail([u[0] for u, _ in pairs]) - tail([v[0] for _, v in pairs])
    safe = sum(new) <= gone and risk < 0.005 and downside > -5
    safe &= all(
        x > t if j < 2 else x < t
        for j, (x, t) in enumerate(zip(limits, THRESHOLDS, strict=True))
    )
    finite = finite_return > -0.05 and finite_fall < 0.005
    return [
        left,
        right,
        BANDS[b],
        *limits,
        sum(new),
        gone,
        events,
        risk,
        downside,
        finite_return,
        finite_fall,
        int(safe),
        int(finite),
    ], gain


def checks(by_band, work):
    rows = by_band[0]
    vectors = {
        (l, r): block([v[l][0] - v[r][0] for _, v, _ in rows], 6)
        for l, alts in GAINS.items()
        for r in alts
    }
    gains = [GAIN.split()]
    ranges = [HARM.split()]
    ruling = [DECISION.split()]
    for ((l, r), d), boot in zip(
        vectors.items(), bootstrap(work, vectors.values()), strict=True
    ):
        a, b = split(d)
        mean, normal, _ = bounds(d, 0.05)
        finite = lower(d, WIDTH)
        n = sum(abs(x) > 1e-8 for x in d)
        met = n >= 10 and min(a, b, normal, boot) > 0
        gains.append(
            [
                l,
                r,
                "return",
                n,
                a,
                b,
                mean,
                normal,
                boot,
                finite,
                0,
                int(met),
                int(finite > 0),
            ]
        )
    save = block([1 - c["Stop"] / 3024 for _, _, c in rows], 6)
    a, b = split(save)
    mean, normal, _ = bounds(save, 0.05)
    limit = lower(save, 2 / 7)
    gains.append(
        [
            "Stop",
            "native144",
            "saved",
            "NA",
            a,
            b,
            mean,
            normal,
            "NA",
            limit,
            0.1,
            int(min(a, b, normal) >= 0.1),
            int(limit >= 0.1),
        ]
    )
    for l, controls in RANGES.items():
        worst = {}
        for r in controls:
            for band in SUPPORT:
                gate, d = check_range(by_band[band], band, l, r)
                ranges.append(gate)
                if r == "Champion":
                    worst[BANDS[band]] = d
        p = [row for row in gains[1:] if row[0] == l]
        q = [row for row in ranges[1:] if row[0] == l]
        positive = all(row[-2] for row in p)
        safe = all(row[-2] for row in q)
        finite = all(row[-1] for row in (*p, *q))
        label = (
            "unresolved"
            if not (positive and safe)
            else "supported"
            if finite
            else "provisional"
        )
        ruling.append(
            [
                l,
                int(positive),
                int(safe),
                int(finite),
                min(worst, key=worst.get),
                min(worst.values()),
                label,
            ]
        )
    return {
        "gains.tsv": table(gains),
        "ranges.tsv": table(ranges),
        "decision.tsv": table(ruling),
    }


def summarize(data, choice, work):
    matrix = [MATRIX.split()]
    contrasts = [EFFECT.split()]
    cross = [CROSS.split()]
    for group in ("main", "transfer"):
        bands = defaultdict(list)
        for name in BLIND:
            for pool in data[name, group]:
                rows = list(variants(pool, choice))
                sums = {k: sum(c[k] for _, _, c in rows) for k in rows[0][1]}
                for rule, bill in sums.items():
                    if rule in ("First", "Early", "G96_4", "G96_8"):
                        expected = 12960
                    elif rule.startswith(("G192_", "GTwo_")):
                        expected = 23328
                    elif rule in ("Stop", "Matched"):
                        expected = (
                            12960 + 1728 * pool.plans[choice["Quota"]][1].bit_count()
                        )
                    else:
                        expected = 18144
                    require(bill == expected, f"wrong bill for {rule}")
                if group == "main":
                    bands[0].extend(rows)
                for row in rows:
                    bands[row[0].band].append(row)
        for b, rows in sorted(bands.items()):
            tag = "equal" if b == 0 else BANDS[b]
            size = 6 if b in (0, 5) else 2
            mid = len(rows) // 2
            for label, subset in (
                ("blind1", rows[:mid]),
                ("blind2", rows[mid:]),
                ("both", rows),
            ):
                for rule in rows[0][1]:
                    values = [v[rule] for _, v, _ in subset]
                    r = [v[0] for v in values]
                    matrix.append(
                        [
                            label,
                            group,
                            tag,
                            rule,
                            len(subset),
                            fmean(c[rule] for _, _, c in subset),
                            *(fmean(x) for x in zip(*values, strict=True)),
                            sum(x < -200 for x in r),
                            tail(r),
                        ]
                    )
            cross.extend(crossed(rows, size, tag))
            for l, controls in RANGES.items():
                for r in dict.fromkeys(
                    chain(controls, ["Count", "Early", "Length", "Suffix", "Force"])
                ):
                    contrasts.append([group, tag, l, r, *effects(rows, size, l, r)])
        if group == "main":
            result = checks(bands, work)
    result.update(
        {
            "matrix.tsv": table(matrix),
            "effects.tsv": table(contrasts),
            "cross.tsv": table(cross),
        }
    )
    return result
