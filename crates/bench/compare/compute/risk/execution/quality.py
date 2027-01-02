"""Charge selection separately and check matched effects on untouched draws."""

import subprocess
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "commitment"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "suffix"))

from analysis import COLUMNS, DIRECTIONS, METRICS, bootstrap_source, resample, upper
from design import bounds, tail
from results import lower, widths
from study import BANDS, BLIND, CAPS, POLICIES, RUST, require, table
from study import desired as study_stop

N = BLIND["blind1"][1]
SUPPORT = {2: widths(0.02), 3: widths(0.45), 4: widths(0.12)}
MEASURES = "panel band cap rule n return goal any repeat reset stay severe tail5"
COMPARED = (
    "panel band cap against gain lo hi any_delta new removed losses worst draw law"
)
ENDPOINTS = "band cap against metric changed delta normal bootstrap finite target met"
TESTS = "band cap chosen new_upper tail_delta tail_lo tail_loss_bound status"
POLICIES_ALL = (*POLICIES, "Guard", "Length")


def overall(rows, choices, cap, rule):
    if rule in ("Guard", "Length"):
        rule = rule[:1] + str(choices[cap, rule[:1]])
    return [x[2][rule][1] for x in rows]


def compare(x, y, rows):
    pairs = list(zip(x, y, strict=True))
    delta = [a[0] - b[0] for a, b in pairs]
    losses = [z for z in delta if z < -1e-8]
    i = delta.index(min(delta))
    return (
        *bounds(delta, 0.05),
        fmean(a[2] - b[2] for a, b in pairs),
        sum(a[0] < -200 <= b[0] for a, b in pairs),
        sum(b[0] < -200 <= a[0] for a, b in pairs),
        len(losses),
        min(losses, default=0.0),
        *(rows[i][:2] if losses else ("NA", "NA")),
    )


def positive(data):
    return min(fmean(data[:N]), fmean(data[N:])) > 0


def tests(binfile, pairs, b, c, gates):
    require(len(pairs) == 2 * N, "missing law draws")
    new = sum(a[0] < -200 <= z[0] for a, z in pairs)
    gone = sum(z[0] < -200 <= a[0] for a, z in pairs)
    rate = upper(new, len(pairs))
    ok = new <= gone and rate < 0.005
    boot = resample(binfile, pairs)
    limits = (
        (-0.001, 0, 0.01, 1, 0.01, 0.01)
        if b == 3
        else (0.005, 0.05, 0.01, 1, 0.01, 0.01)
    )
    for j, k in enumerate(COLUMNS):
        d = [a[k] - z[k] for a, z in pairs]
        effect, lo, hi = bounds(d, 0.05)
        sign = DIRECTIONS[j]
        count = sum(abs(v) > 1e-8 for v in d)
        require(abs(boot[j][0] - effect) < 1e-9, "bootstrap point")
        normal, check = (hi, boot[j][2]) if sign == 1 else (lo, boot[j][1])
        good = [-sign * v for v in d]
        finite = lower(good, SUPPORT[b][j])
        met = max(sign * normal, sign * check, -finite) < limits[j]
        if b == 3 and j < 2:
            met &= count >= 10 and positive(good)
        if j == 1:
            conservative = -20 * lower([min(v, 0.0) for v in d], SUPPORT[b][j])
        ok &= met
        gates.append(
            (
                BANDS[b],
                c,
                "Suffix",
                METRICS[j],
                count,
                effect,
                normal,
                check,
                -sign * finite,
                sign * limits[j],
                int(met),
            )
        )
    diff = tail([x[0] for x, _ in pairs]) - tail([x[0] for _, x in pairs])
    require(abs(boot[-1][0] - diff) < 1e-9, "bootstrap tail")
    ok &= boot[-1][1] > -5
    return rate, diff, boot[-1][1], conservative, ok


def summarize(data, choices, work):
    binary = work / "resample"
    subprocess.run([*RUST, bootstrap_source(work), "-o", binary], check=True)
    matrix, comparisons, gates, decision = [
        [h.split()] for h in (MEASURES, COMPARED, ENDPOINTS, TESTS)
    ]
    observed = [
        [
            "band",
            "cap",
            "guard",
            "length",
            "interrupt",
            "changed",
            "skills",
            "failures",
            "fraction",
        ]
    ]
    for c in CAPS:
        combined = {}
        results = []
        label = f"G{choices[c, 'G']}"
        for b in BANDS:
            for panel in (*BLIND, "both"):
                rows = [r for p in BLIND if panel in ("both", p) for r in data[p, b, c]]
                views = {name: overall(rows, choices, c, name) for name in POLICIES_ALL}
                for name, v in views.items():
                    matrix.append(
                        (
                            panel,
                            BANDS[b],
                            c,
                            name,
                            len(v),
                            *(fmean(col) for col in list(zip(*v, strict=True))[:6]),
                            sum(x[0] < -200 for x in v),
                            tail([x[0] for x in v]),
                        )
                    )
                    if name != "Guard":
                        comparisons.append(
                            (
                                panel,
                                BANDS[b],
                                c,
                                name,
                                *compare(views["Guard"], v, rows),
                            )
                        )
            require(panel == "both", "combined results required")
            n = sum(x[4] for x in rows)
            lost = sum(x[3] for x in rows)
            active = sum(
                study_stop("3" * 18, label, x[3], x[4]) == "1" * 18 for x in rows
            )
            changed = sum(x[2][label][0] != x[2]["Suffix"][0] for x in rows)
            observed.append(
                (
                    BANDS[b],
                    c,
                    label,
                    f"L{choices[c, 'L']}",
                    active,
                    changed,
                    n,
                    lost,
                    lost / n,
                )
            )
            if b == 4:
                continue
            combined[b] = views
            *stats, met = tests(
                binary,
                list(zip(views["Guard"], views["Suffix"], strict=True)),
                b,
                c,
                gates,
            )
            results.append(met)
            decision.append((BANDS[b], c, label, *stats, "pass" if met else "unproven"))
        for base in ("Length", "Interrupt"):
            diffs = [
                [x[0] - y[0] for x, y in zip(views["Guard"], views[base], strict=True)]
                for views in combined.values()
            ]
            d = [(x + y) / 2 for x, y in zip(*diffs, strict=True)]
            effect, normal, _ = bounds(d, 0.05)
            finite = lower(d, (SUPPORT[2][1] + SUPPORT[3][1]) / 2)
            met = min(normal, finite) > 0 and positive(d)
            gates.append(
                (
                    "outer",
                    c,
                    base,
                    "return",
                    sum(abs(z) > 1e-8 for z in d),
                    effect,
                    normal,
                    "NA",
                    finite,
                    0,
                    int(met),
                )
            )
            results.append(met)
        decision.append(
            (
                "joint",
                c,
                label,
                "NA",
                "NA",
                "NA",
                "NA",
                "pass" if all(results) else "unproven",
            )
        )
    return {
        "matrix.tsv": table(matrix),
        "effects.tsv": table(comparisons),
        "gates.tsv": table(gates),
        "decision.tsv": table(decision),
        "usage.tsv": table(observed),
    }
