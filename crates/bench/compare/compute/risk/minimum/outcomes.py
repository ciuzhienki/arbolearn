"""Select productive fixed controls before testing the protected allocation."""

import csv
import math
import subprocess
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from design import BANDS, BLIND, CAPS, TASKS, bounds, table, tail
from review import require
from runner import FIXED

LIMITS = (-1000, -200)
FIELDS = ("any", "return", "goal", "reset", "stay")
INDEX = (2, 0, 1, 4, 5)


def productive(values, winner):
    return (
        values[1] >= winner[1] - 1
        and values[2] >= winner[2] - 0.01
        and values[3] <= winner[3] + 1
        and values[4] <= winner[4] + 0.01
    )


def select(data):
    refs = {}
    rows = [
        [
            "task",
            "cap",
            "fixed",
            *(phase + field for phase in ("dev_", "val_") for field in FIELDS),
            "eligible",
            "by_return",
            "by_risk",
        ]
    ]
    for task, (_, band) in TASKS.items():
        for cap in CAPS:
            dev, val = [
                {
                    name: tuple(
                        fmean(x[i] for x in data[panel, band, cap][name]) for i in INDEX
                    )
                    for name in FIXED
                }
                for panel in ("development", "validation")
            ]
            pooled = {
                x: tuple((a + b) / 2 for a, b in zip(dev[x], val[x], strict=True))
                for x in FIXED
            }
            best = max(FIXED, key=lambda x: pooled[x][1])
            eligible = [x for x in FIXED if productive(pooled[x], pooled[best])]
            safest = min(eligible, key=lambda x: pooled[x][0])
            refs[task, cap, "local"] = best, safest
            for x in FIXED:
                rows.append(
                    (
                        task,
                        cap,
                        x,
                        *dev[x],
                        *val[x],
                        int(x in eligible),
                        best,
                        safest,
                    )
                )
    return refs, table(rows)


def resample(binary, pairs, family):
    repeats = 100000 if family > 1 else 4096
    lines = [f"{repeats} {family}"]
    for x, y in pairs:
        fields = (x[0], y[0], *(v[i] for i in INDEX for v in (x, y)))
        lines.append(" ".join(map(str, fields)))
    raw = subprocess.check_output([binary], input="\n".join(lines), text=True)
    result = [tuple(map(float, row.split())) for row in raw.splitlines()]
    require(len(result) == 6, "missing bootstrap")
    return result


def ok(values, primary):
    risk, reward, goal, reset, stay = values
    return (
        (risk < -0.001 if primary else risk < 0.005)
        and reward > -1
        and goal > -0.01
        and reset < 1
        and stay < 0.01
    )


def upper(k, n):
    """Invert the lower binomial tail for an exact one-sided upper bound."""
    if k == n:
        return 1.0
    low, high = 0.0, 1.0
    coefficients = [math.comb(n, j) for j in range(k + 1)]
    for _ in range(60):
        p = (low + high) / 2
        mass = sum(c * p**j * (1 - p) ** (n - j) for j, c in enumerate(coefficients))
        if mass > 0.05:
            low = p
        else:
            high = p
    return high


def row(pairs, draws, band, binary, family):
    primary = band % 2 == 1
    family = family if primary else 1
    boot = resample(binary, pairs, family)
    n = len(pairs)
    half = n // 2
    result = []
    for j, i in enumerate(INDEX):
        delta = [a[i] - b[i] for a, b in pairs]
        center, low, high = bounds(delta, 0.10 / family)
        point, lo, hi = boot[j]
        require(abs(point - center) < 1e-9, "different paired mean")
        result.append(
            (center, low, high, lo, hi, fmean(delta[:half]), fmean(delta[half:]))
        )
    panels = not primary or max(result[0][-2:]) < 0
    normal, sensitivity = (
        ok([x[k + int(j not in (1, 2))] for j, x in enumerate(result)], primary)
        for k in (1, 3)
    )
    limit = LIMITS[band // 2]
    left = [a[0] for a, _ in pairs]
    right = [b[0] for _, b in pairs]
    dt = tail(left) - tail(right)
    require(abs(boot[-1][0] - dt) < 1e-9, "different lower tail")
    repeated = fmean(a[3] - b[3] for a, b in pairs)
    new = sum(a[0] < limit <= b[0] for a, b in pairs)
    removed = sum(b[0] < limit <= a[0] for a, b in pairs)
    risk = [a[2] - b[2] for a, b in pairs]
    reward = [a[0] - b[0] for a, b in pairs]
    worst = max(range(n), key=risk.__getitem__)
    rare_upper = upper(new, n)
    informative = sum(abs(x) > 1e-8 for x in risk)
    extra = repeated < 0.01 and rare_upper < 0.01 and boot[-1][1] > -5
    passed = panels and normal and sensitivity and extra
    return (
        n,
        family,
        *(v for x in result for v in x),
        repeated,
        dt,
        *boot[-1][1:],
        new,
        removed,
        rare_upper,
        informative,
        sum(x > 1e-8 for x in risk),
        max(risk),
        *draws[worst],
        sum(x < -1e-8 for x in reward),
        min(reward),
        *draws[reward.index(min(reward))],
        int(panels) if primary else "NA",
        int(normal),
        int(sensitivity),
        int(extra),
        "NA" if informative < 10 else int(passed),
    )


def contrasts(study, refs, binary):
    rows = [
        [
            "band",
            "cap",
            "reference",
            "mode",
            "n",
            "family",
            *(
                field + "_" + stat
                for field in FIELDS
                for stat in (
                    "delta",
                    "lo",
                    "hi",
                    "boot_lo",
                    "boot_hi",
                    "panel1",
                    "panel2",
                )
            ),
            "repeated",
            "tail_delta",
            "tail_lo",
            "tail_hi",
            "introduced",
            "removed",
            "introduced_upper",
            "risk_changed",
            "risk_losses",
            "worst_risk",
            "risk_id",
            "risk_law",
            "return_losses",
            "worst_return",
            "return_id",
            "return_law",
            "panels",
            "normal",
            "bootstrap",
            "tails_and_repeats",
            "gate",
        ]
    ]
    family = sum(len({"u", "p", *modes}) for modes in refs.values())
    for task, bands in TASKS.items():
        for cap in CAPS:
            winner, safest = refs[task, cap, "local"]
            for band in bands:
                draws = [
                    draw for panel in BLIND for draw in study.draws[panel, band, cap]
                ]
                unique = {}
                for label, mode in (
                    ("original", "u"),
                    ("matched", "p"),
                    ("return", winner),
                    ("risk", safest),
                ):
                    if mode not in unique:
                        pairs = []
                        for panel in BLIND:
                            data = study.data[panel, band, cap]
                            pairs.extend(zip(data["g"], data[mode], strict=True))
                        require(
                            len(pairs) == len(draws) == 768, "incomplete comparison"
                        )
                        unique[mode] = row(pairs, draws, band, binary, family)
                    rows.append((BANDS[band], cap, label, mode, *unique[mode]))
    return table(rows)


def decision(report):
    """A missing contrast must never promote the allocation."""
    distinct = {}
    for row in csv.DictReader(report.splitlines(), delimiter="\t"):
        key = (row["band"], row["cap"], row["mode"])
        require(
            distinct.setdefault(key, row["gate"]) == row["gate"],
            "duplicate gate changed",
        )
    rows = [["band", "cap", "unique", "passed", "failed", "insufficient", "recommend"]]
    for band, cap in [*((b, str(c)) for b in BANDS for c in CAPS), ("all", "all")]:
        gates = [
            v for k, v in distinct.items() if band == "all" or k[:2] == (band, cap)
        ]
        require(len(gates) >= 2 and set(gates) <= {"0", "1", "NA"}, "missing gate")
        rows.append(
            [
                band,
                cap,
                len(gates),
                *(gates.count(x) for x in ("1", "0", "NA")),
                int(set(gates) == {"1"}),
            ]
        )
    return table(rows)
