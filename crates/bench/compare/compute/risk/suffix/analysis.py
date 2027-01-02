"""Paired tests and guardrails for the two allocations specified in the protocol."""

import math
import subprocess
import sys
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "minimum"), str(ROOT)]

from design import BANDS, BLIND, bounds, table, tail
from outcomes import FIELDS, INDEX, productive
from review import require
from sample_paths import BASE, NAMES, RUST

FIXED = ("0", "25", "50", "75", "p")
METRICS = (*FIELDS, "repeat")
COLUMNS = (*INDEX, 3)
DIRECTIONS = (1, -1, -1, 1, 1, 1)
LIMITS = (0.005, 1.0, 0.01, 1.0, 0.01, 0.01)


def choose(data):
    rows = [
        [
            "readout",
            "fixed",
            *(phase + field for phase in ("dev_", "val_") for field in FIELDS),
            "eligible",
            "by_return",
            "by_risk",
        ]
    ]
    refs = {}
    for model in ("", "s"):
        dev, val = [
            {
                m: tuple(
                    fmean(x[i] for x in data[panel, 3, 96][model + m]) for i in INDEX
                )
                for m in FIXED
            }
            for panel in ("development", "validation")
        ]
        pooled = {
            m: tuple((a + b) / 2 for a, b in zip(dev[m], val[m], strict=True))
            for m in FIXED
        }
        best = max(FIXED, key=lambda m: pooled[m][1])
        eligible = [m for m in FIXED if productive(pooled[m], pooled[best])]
        safest = min(eligible, key=lambda m: pooled[m][0])
        refs[model] = (best, safest)
        for m in FIXED:
            rows.append(
                (
                    "Suffix" if model else "Direct",
                    m,
                    *dev[m],
                    *val[m],
                    int(m in eligible),
                    best,
                    safest,
                )
            )
    return refs, table(rows)


def exact(introduced, removed):
    n = introduced + removed
    return sum(math.comb(n, j) for j in range(introduced + 1)) / (1 << n)


def upper(k, n):
    """Invert a binomial lower tail at 0.025 without large floating-point coefficients."""
    if k == n:
        return 1.0
    logs = [math.log(math.comb(n, j)) for j in range(k + 1)]
    low, high = 0.0, 1.0
    for _ in range(52):
        p = (low + high) / 2
        a, b = math.log(p), math.log1p(-p)
        if (
            math.fsum(math.exp(v + j * a + (n - j) * b) for j, v in enumerate(logs))
            > 0.025
        ):
            low = p
        else:
            high = p
    return high


def bootstrap_source(work):
    """Reuse the stratified sampler with one more endpoint and a common tail level."""
    text = (BASE / "resample.rs").read_text().split("#[cfg(test)]")[0]
    for anchor, value in (
        ("; 6]", "; 7]"),
        ("; 5]", "; 6]"),
        ("result[5]", "result[6]"),
        ("result[..5]", "result[..6]"),
        ("if i == 5 { 1 } else { family }", "family"),
    ):
        require(anchor in text, "bootstrap source changed")
        text = text.replace(anchor, value)
    source = work / "resample.rs"
    source.write_text(text)
    return source


def resample(binary, pairs):
    lines = ["50000 2"]
    for a, b in pairs:
        fields = (a[0], b[0], *(x[k] for k in COLUMNS for x in (a, b)))
        lines.append(" ".join(map(str, fields)))
    text = subprocess.check_output([binary], input="\n".join(lines), text=True)
    stats = [tuple(map(float, x.split())) for x in text.splitlines()]
    require(len(stats) == 7, "missing bootstrap")
    return stats


def matrix(study):
    fields = [
        "return",
        "goal",
        "any",
        "repeated",
        "reset",
        "stay",
        "uniform_return",
        "uniform_goal",
        "uniform_any",
        "uniform_repeat",
        "uniform_reset",
    ]
    rows = [
        [
            "panel",
            "band",
            "policy",
            "n",
            *fields,
            "tail5",
            "severe",
            "direct",
            "return_gain",
            "losses",
            "worst_return",
            "draw",
            "law",
        ]
    ]
    for panels in (BLIND, BLIND[:1], BLIND[1:]):
        for band in (2, 3):
            names = {
                m: [x for p in panels for x in study.data[p, band, 96][m]]
                for m in NAMES
            }
            ids = [x for p in panels for x in study.draws[p, band, 96]]
            for name, values in names.items():
                ref = name.removeprefix("s")
                delta = [a[0] - b[0] for a, b in zip(values, names[ref], strict=True)]
                worst = delta.index(min(delta))
                rows.append(
                    (
                        "both" if len(panels) == 2 else panels[0],
                        BANDS[band],
                        name,
                        len(values),
                        *(fmean(col) for col in zip(*values, strict=True)),
                        tail([x[0] for x in values]),
                        sum(x[0] < -200 for x in values),
                        ref,
                        fmean(delta),
                        sum(x < -1e-8 for x in delta),
                        delta[worst],
                        *ids[worst],
                    )
                )
    return table(rows)


def evaluate(binary, pairs, ids):
    require(len(pairs) == len(ids) == 1536, "incomplete panels")
    new = sum(a[0] < -200 <= b[0] for a, b in pairs)
    removed = sum(b[0] < -200 <= a[0] for a, b in pairs)
    panels = [
        sum(int(y[0] < -200) - int(x[0] < -200) for x, y in pairs[i : i + 768])
        for i in (0, 768)
    ]
    risk = upper(new, len(pairs))
    p = exact(new, removed)
    ok = risk < 0.005 and new <= removed
    bootstrap = resample(binary, pairs)
    effects = []
    for j, (col, direction, limit) in enumerate(
        zip(COLUMNS, DIRECTIONS, LIMITS, strict=True)
    ):
        delta = [x[col] - y[col] for x, y in pairs]
        mean, lo, hi = bounds(delta, 0.05)
        point, lower, higher = bootstrap[j]
        require(abs(point - mean) < 1e-9, "bootstrap estimate")
        normal, check = (hi, higher) if direction > 0 else (lo, lower)
        ok = ok and max(direction * normal, direction * check) < limit
        effects.extend((mean, normal, check))
    dr = [x[0] - y[0] for x, y in pairs]
    changed = sum(abs(x) > 1e-8 for x in dr)
    worst = dr.index(min(dr))
    dt = tail([x[0] for x, _ in pairs]) - tail([y[0] for _, y in pairs])
    require(abs(bootstrap[-1][0] - dt) < 1e-9, "bootstrap tail")
    ok = ok and bootstrap[-1][1] > -5
    harm = "blocked" if not ok else "insufficient" if changed < 10 else "pass"
    reduction = (
        "insufficient"
        if new + removed < 6
        else "pass"
        if p <= 0.025 and min(panels) > 0
        else "unproven"
    )
    fields = (
        new,
        removed,
        *panels,
        risk,
        f"{p:.9g}",
        changed,
        sum(x < -1e-8 for x in dr),
        dr[worst],
        *ids[worst],
        *effects,
        dt,
        bootstrap[-1][1],
    )
    return fields, harm, reduction


def analyze(study, refs, work):
    binary = work / "resample"
    subprocess.run([*RUST, bootstrap_source(work), "-o", binary], check=True)
    header = [
        "band",
        "mode",
        "control",
        "reference",
        "introduced",
        "removed",
        "net_removed1",
        "net_removed2",
        "upper",
        "exact_p",
        "changed",
        "losses",
        "worst",
        "draw",
        "law",
    ]
    rows = [
        [
            *header,
            *(
                field + "_" + stat
                for field in METRICS
                for stat in ("delta", "normal", "bootstrap")
            ),
            "tail_delta",
            "tail_lower",
            "harm_check",
            "reduction_test",
        ]
    ]
    decisions = [
        ["mode", "role", "paired", "delayed_controls", "rare_checks", "recommend"]
    ]
    for mode in ("75", "g"):
        gates = {}
        for band in (3, 2):
            values = {
                m: [x for p in BLIND for x in study.data[p, band, 96][m]] for m in NAMES
            }
            ids = [x for p in BLIND for x in study.draws[p, band, 96]]
            cache = {}
            for label, ref in zip(
                ("paired", "return", "risk"), (mode, *refs[""]), strict=True
            ):
                if ref not in cache:
                    cache[ref] = evaluate(
                        binary,
                        list(zip(values["s" + mode], values[ref], strict=True)),
                        ids,
                    )
                fields, harm, reduction = cache[ref]
                primary = band == 3 and label == "paired"
                rows.append(
                    (
                        BANDS[band],
                        mode,
                        label,
                        ref,
                        *fields,
                        harm,
                        reduction if primary else "NA",
                    )
                )
                gates[band, label] = reduction if primary and harm == "pass" else harm
        delayed = [gates[3, x] for x in ("return", "risk")]
        transfer = [gates[2, x] for x in ("paired", "return", "risk")]

        def combine(group):
            return (
                "blocked"
                if "blocked" in group
                else "insufficient"
                if "insufficient" in group
                else "pass"
            )

        decisions.append(
            (
                mode,
                "candidate" if mode == "75" else "mechanism",
                gates[3, "paired"],
                combine(delayed),
                combine(transfer),
                int(mode == "75" and all(x == "pass" for x in gates.values())),
            )
        )
    return {
        "primary.tsv": table(rows),
        "decision.tsv": table(decisions),
        "matrix.tsv": matrix(study),
    }
