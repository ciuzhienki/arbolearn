"""Predeclared paired checks and descriptive prices of another decision."""

import math
import subprocess
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "suffix"))

from analysis import (
    COLUMNS,
    DIRECTIONS,
    LIMITS,
    METRICS,
    bootstrap_source,
    resample,
    upper,
)
from design import BANDS, BLIND, bounds, table, tail
from review import require
from trial import CAPS, PANEL_SIZE, POLICIES, RUST

CONTRASTS = (
    ("Primitive", "Suffix"),
    ("Interrupt", "Suffix"),
    ("Primitive", "Interrupt"),
    ("Primitive", "Force"),
)

PAIRED = "panel band cap left right gain lo hi extra prefer price new removed losses absolute_loss worst draw law"
BOUNDS = "band cap metric changed delta normal bootstrap bounded target met"
DECISIONS = "band cap q new removed upper tail lower tail_loss_bound finite_tail floor status family"
METRICS_OUT = "return goal any repeat reset stay lookups inside starts reached solo_falls first_falls later_falls"


def widths(hazard):
    q = 1 - (1 - hazard) ** 3
    repeat = sum(q**k for k in (2, 3, 4))
    return (q, 46 + 99 * (q + repeat), 1, 63, 1, repeat)


def lower(values, w):
    """Invert the product bound and allow for stored scores rounded to 12 places."""
    require(bool(values) and w > 0, "empty sample or missing support")
    require(min(values) >= -w - 1e-9 and max(values) <= w + 1e-9, "outside support")
    if min(values) <= -w + 2e-12:
        return -w
    logs = math.fsum(math.log1p((x - 2e-12) / w) for x in values)
    return w * math.expm1((logs + math.log(0.025)) / len(values))


def price(return_gain, extra):
    """When is the left policy preferable at a nonnegative price per lookup?"""
    gain = 0 if abs(return_gain) <= 1e-8 else return_gain
    if abs(extra) <= 1e-8:
        return ("always" if gain > 0 else "never" if gain < 0 else "tie"), "NA"
    if gain == 0:
        return ("zero_tie" if extra > 0 else "above"), 0.0
    if extra > 0:
        return ("below", gain / extra) if gain > 0 else ("never", "NA")
    return ("above", gain / extra) if gain < 0 else ("always", "NA")


def contrast(pairs, draws):
    diff = [x[0] - y[0] for x, y in pairs]
    loss = [z for z in diff if z < -1e-8]
    worst = diff.index(min(diff))
    gain, lo, hi = bounds(diff, 0.05)
    extra = fmean(x[11] - y[11] for x, y in pairs)
    return (
        gain,
        lo,
        hi,
        extra,
        *price(gain, extra),
        sum(x[0] < -200 <= y[0] for x, y in pairs),
        sum(y[0] < -200 <= x[0] for x, y in pairs),
        len(loss),
        -sum(loss) / len(pairs),
        min(loss, default=0.0),
        *(draws[worst][1:3] if loss else ("NA", "NA")),
    )


def evaluate(binary, pairs, band, cap, gates):
    require(len(pairs) == 2 * PANEL_SIZE, "incomplete paired panels")
    bootstrap = resample(binary, pairs)
    new = sum(x[0] < -200 <= y[0] for x, y in pairs)
    removed = sum(y[0] < -200 <= x[0] for x, y in pairs)
    risk = upper(new, len(pairs))
    safe = new <= removed and risk < 0.005
    enough = True
    improved = True
    support = widths(0.45 if band == 3 else 0.02)
    targets = (-0.001, 0, *LIMITS[2:]) if band == 3 else LIMITS
    for j, k in enumerate(COLUMNS):
        d = [x[k] - y[k] for x, y in pairs]
        changed = sum(abs(z) > 1e-8 for z in d)
        mean, lo, hi = bounds(d, 0.05)
        point, low, high = bootstrap[j]
        require(abs(mean - point) <= 1e-9, "paired mean")
        sign = DIRECTIONS[j]
        finite = lower([-sign * z for z in d], support[j])
        normal, boot = (lo, low) if sign == -1 else (hi, high)
        ok = max(sign * normal, sign * boot, -finite) < targets[j]
        if band == 3 and j < 2:
            improved &= ok and all(
                sign * fmean(group) < 0 for group in (d[:PANEL_SIZE], d[PANEL_SIZE:])
            )
            enough &= changed >= 10
        else:
            safe &= ok
        if j == 1:
            enough &= changed >= 10
            worst_tail = -20 * lower([min(x, 0.0) for x in d], support[j])
        gates.append(
            (
                BANDS[band],
                cap,
                METRICS[j],
                changed,
                mean,
                normal,
                boot,
                -sign * finite,
                sign * targets[j],
                int(ok),
            )
        )
    tail_delta, tail_lo, _ = bootstrap[-1]
    require(
        abs(
            tail_delta
            - (tail([x[0] for x, _ in pairs]) - tail([y[0] for _, y in pairs]))
        )
        < 1e-9,
        "tail",
    )
    safe &= tail_lo > -5
    floor = band == 3 and fmean(y[2] for _, y in pairs) <= 0.001
    status = (
        "blocked"
        if not safe
        else "insufficient"
        if not enough or floor
        else "pass"
        if improved
        else "unproven"
    )
    return (
        BANDS[band],
        cap,
        support[0],
        new,
        removed,
        risk,
        tail_delta,
        tail_lo,
        worst_tail,
        "within" if worst_tail < 5 else "unresolved",
        int(floor),
        status,
    )


def summarize(data, work):
    binary = work / "resample"
    subprocess.run([*RUST, bootstrap_source(work), "-o", binary], check=True)
    matrix = [("panel band cap policy n " + METRICS_OUT + " severe tail5").split()]
    paired = [PAIRED.split()]
    gates = [BOUNDS.split()]
    decisions = [DECISIONS.split()]
    for band in (2, 3):
        for cap in CAPS:
            pool = data[band, cap]
            require(
                [x[0] for x in pool] == [p for p in BLIND for _ in range(PANEL_SIZE)],
                "panel order",
            )
            for panel in ("both", *BLIND):
                draws = [row for row in pool if panel in ("both", row[0])]
                views = {k: [x[3][k] for x in draws] for k in POLICIES}
                for name, rows in views.items():
                    stats = [fmean(col) for col in zip(*rows, strict=True)]
                    stats[14] = sum(x[14] for x in rows)
                    matrix.append(
                        (
                            panel,
                            BANDS[band],
                            cap,
                            name,
                            len(rows),
                            *stats[:6],
                            *stats[11:],
                            sum(x[0] < -200 for x in rows),
                            tail([x[0] for x in rows]),
                        )
                    )
                for a, b in CONTRASTS:
                    pairs = list(zip(views[a], views[b], strict=True))
                    paired.append(
                        (panel, BANDS[band], cap, a, b, *contrast(pairs, draws))
                    )
                    if panel == "both" and (a, b) == CONTRASTS[0]:
                        decisions.append(evaluate(binary, pairs, band, cap, gates))
    family = "supported" if all(row[-1] == "pass" for row in decisions[1:]) else "hold"
    decisions[1:] = [(*row, family) for row in decisions[1:]]
    return {
        "matrix.tsv": table(matrix),
        "paired.tsv": table(paired),
        "bounds.tsv": table(gates),
        "decision.tsv": table(decisions),
    }
